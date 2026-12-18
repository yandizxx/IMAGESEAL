"""Regression tests for Imageseal Imageseal Goldfish blind-review sealing fixes."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from imageseal import (
    DecisionEngine,
    FunctionGatePlugin,
    GateRegistry,
    GateResult,
    LoadedImage,
    PathSecurityError,
    evaluate_batch,
    load_policy_text,
    run_batch_qa,
)
from imageseal.comfyui_node import _to_mask_list
from imageseal.gates_l1 import check_edge_fringe
from imageseal.gates_l2 import ONNXEmbeddingGate
from imageseal.policy import EdgeFringeGateConfig, ONNXEmbeddingConfig
from imageseal.runner import _classify_manifest_action


def _make_clean_img(name: str = "clean.png", seed: int = 1) -> LoadedImage:
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    r = (100 + 80 * (xx / 128) + 25 * np.sin((xx + seed * 7) / 8.0)).clip(20, 235)
    g = (150 - 70 * (yy / 128) + 25 * np.cos((yy + seed * 5) / 9.0)).clip(20, 235)
    b = (90 + 90 * ((xx + yy) / 256)).clip(20, 235)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return LoadedImage(Path(name), arr, 128, 128, False, "PNG")


class TestV214GoldfishSealing(unittest.TestCase):
    def test_b1_plugin_timeout_error_without_eff_timeout_isolated(self) -> None:
        reg = GateRegistry()

        def _timeout_plugin(_ctx):
            raise TimeoutError("simulated socket timeout")

        reg.register(FunctionGatePlugin(name="external_judge", tier="L3", fn=_timeout_plugin, hard_gate=False))
        policy = load_policy_text("name: minimal\ngates:\n  blur: { enabled: false }\n")
        res = evaluate_batch([_make_clean_img()], policy, registry=reg)
        self.assertEqual(res.reviewed, 1)
        self.assertEqual(res.rejected, 0)
        self.assertIn("PLUGIN_TIMEOUT", res.results[0]["reason_codes"])

    def test_b2_absolute_index_path_outside_out_dir_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            Image.fromarray(_make_clean_img().rgb).save(in_dir / "a.png")
            outside_target = root / "victim.json"
            outside_target.write_text("do-not-overwrite", encoding="utf-8")

            policy = load_policy_text(
                f"""
name: escape_test
gates:
  resolution: {{ enabled: false }}
  blur: {{ enabled: false }}
  clipping: {{ enabled: false }}
  flat_frame: {{ enabled: false }}
  noise: {{ enabled: false }}
  border_collage: {{ enabled: false }}
  near_duplicate:
    enabled: true
    index_path: "{outside_target}"
"""
            )
            with self.assertRaises(PathSecurityError):
                run_batch_qa(in_dir, out_dir, policy, route_mode="none")
            self.assertEqual(outside_target.read_text(encoding="utf-8"), "do-not-overwrite")

    def test_b3_route_symlink_rerun_cleans_stale_and_copy_replaces_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            Image.new("RGB", (128, 128), (128, 128, 128)).save(in_dir / "flat.png")

            lenient = load_policy_text(
                """
name: lenient
gates:
  resolution: { enabled: false }
  blur: { enabled: false }
  clipping: { enabled: false }
  flat_frame: { enabled: false }
  noise: { enabled: false }
  border_collage: { enabled: false }
  near_duplicate: { enabled: false }
"""
            )
            strict = load_policy_text(
                """
name: strict
gates:
  resolution: { enabled: false }
  blur: { enabled: false }
  clipping: { enabled: false }
  flat_frame: { enabled: true, min_luma_std: 10.0, min_dynamic_range: 20.0 }
  noise: { enabled: false }
  border_collage: { enabled: false }
  near_duplicate: { enabled: false }
"""
            )
            # Run 1: symlink to pass/
            run_batch_qa(in_dir, out_dir, lenient, route_mode="symlink")
            self.assertTrue((out_dir / "pass" / "flat.png").is_symlink())

            # Run 2: copy to pass/ must replace symlink with real file
            run_batch_qa(in_dir, out_dir, lenient, route_mode="copy")
            self.assertFalse((out_dir / "pass" / "flat.png").is_symlink())
            self.assertTrue((out_dir / "pass" / "flat.png").is_file())

            # Run 3: symlink to pass/ then strict symlink to reject/ must unlink pass/ symlink
            run_batch_qa(in_dir, out_dir, lenient, route_mode="symlink")
            self.assertTrue((out_dir / "pass" / "flat.png").is_symlink())
            run_batch_qa(in_dir, out_dir, strict, route_mode="symlink")
            self.assertFalse((out_dir / "pass" / "flat.png").exists())
            self.assertFalse((out_dir / "pass" / "flat.png").is_symlink())
            self.assertTrue((out_dir / "reject" / "flat.png").is_symlink())

    def test_b4_comfyui_bool_and_01_int_masks_preserved(self) -> None:
        bool_mask = np.zeros((32, 32), dtype=np.bool_)
        bool_mask[8:24, 8:24] = True
        out_bool = _to_mask_list(bool_mask, batch_size=1, semantics="editable_region")
        self.assertIsInstance(out_bool, np.ndarray)
        self.assertEqual(int(np.count_nonzero(out_bool)), 256)

        int01_mask = np.zeros((32, 32), dtype=np.uint8)
        int01_mask[8:24, 8:24] = 1
        out_int01 = _to_mask_list(int01_mask, batch_size=1, semantics="editable_region")
        self.assertIsInstance(out_int01, np.ndarray)
        self.assertEqual(int(np.count_nonzero(out_int01)), 256)

    def test_b5_onnx_optional_fails_closed_to_review_with_stderr(self) -> None:
        img = _make_clean_img()
        cfg = ONNXEmbeddingConfig(enabled=True, required=False, model_path="/nonexistent/model.onnx")
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            res = ONNXEmbeddingGate(cfg).evaluate(img, img)
        self.assertEqual(res.status, "REVIEW")
        self.assertEqual(res.reason_code, "MODEL_UNAVAILABLE")
        self.assertIn("WARNING", buf.getvalue())

    def test_b6_evaluate_batch_prunes_stage3_non_pass_from_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx_rel = Path("test_b6_idx.json")
            orig_cwd = Path.cwd()
            try:
                import os

                os.chdir(tmp)
                # 3 green images + 1 red outlier -> outlier rejected by batch_consistency
                imgs = []
                for i in range(3):
                    rng = np.random.default_rng(100 + i)
                    arr = np.zeros((64, 64, 3), dtype=np.uint8)
                    arr[..., 0] = rng.integers(20, 45, size=(64, 64), dtype=np.uint8)
                    arr[..., 1] = rng.integers(150, 220, size=(64, 64), dtype=np.uint8)
                    arr[..., 2] = rng.integers(25, 55, size=(64, 64), dtype=np.uint8)
                    imgs.append(LoadedImage(Path(f"g{i}.png"), arr, 64, 64, False, "PNG"))
                outlier = np.full((64, 64, 3), (220, 20, 20), dtype=np.uint8)
                outlier[:, ::4, 0] = 240
                imgs.append(LoadedImage(Path("outlier.png"), outlier, 64, 64, False, "PNG"))

                policy = load_policy_text(
                    f"""
name: stage3_prune
gates:
  resolution: {{ enabled: false }}
  blur: {{ enabled: false }}
  clipping: {{ enabled: false }}
  flat_frame: {{ enabled: false }}
  noise: {{ enabled: false }}
  border_collage: {{ enabled: false }}
  near_duplicate:
    enabled: true
    index_path: "{idx_rel.as_posix()}"
  batch_consistency:
    enabled: true
    min_batch_size: 3
    outlier_z_threshold: 1.5
    min_color_outlier_dist: 0.15
hard_gate_rules:
  require_batch_color_coherence: true
"""
                )
                res = evaluate_batch(imgs, policy)
                self.assertIn(3, res.rejected_indices)
                saved = json.loads((Path(tmp) / idx_rel).read_text(encoding="utf-8"))
                saved_names = {entry["file_label"] for entry in saved.get("entries", [])}
                self.assertNotIn("outlier.png", saved_names)
            finally:
                os.chdir(orig_cwd)

    def test_m_inference_and_ocr_errors_are_fix_config_not_reroll(self) -> None:
        engine = DecisionEngine()
        for code in ("INFERENCE_ERROR", "OCR_ERROR"):
            decision = engine.decide(
                [GateResult(gate="test", status="REJECT", reason_code=code, hard_gate=True)]
            )
            self.assertFalse(decision.recommend_reroll)
            self.assertEqual(_classify_manifest_action([code], "REJECT"), "fix_config")

    def test_m_edge_fringe_1d_and_none_mask_safe(self) -> None:
        img = _make_clean_img()
        cfg = EdgeFringeGateConfig(enabled=True)
        res_1d = check_edge_fringe(img, np.zeros((32,), dtype=bool), cfg)
        self.assertEqual(res_1d.status, "REJECT")
        self.assertEqual(res_1d.reason_code, "INVALID_MASK")
        res_none = check_edge_fringe(img, None, cfg)  # type: ignore[arg-type]
        self.assertEqual(res_none.status, "REJECT")
        self.assertEqual(res_none.reason_code, "MASK_MISSING")

    def test_b7_eval_scaffold_smoke_bom_corrupt_and_dedup(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        script = repo_root / "eval" / "eval_prefilter.py"
        env = {"PYTHONPATH": str(repo_root / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # 1. --smoke-demo must achieve 0% false reject and let extra_fingers pass L1
            smoke_out = tmp_p / "smoke"
            proc = subprocess.run(
                [sys.executable, str(script), "--smoke-demo", "--out", str(smoke_out)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            smoke_rep = json.loads((smoke_out / "prefilter_eval_report.json").read_text(encoding="utf-8"))
            self.assertEqual(smoke_rep["metrics"]["false_reject_rate"], 0.0)
            self.assertEqual(smoke_rep["metrics"]["imageseal_reject"], 3)
            self.assertEqual(smoke_rep["by_human_reject_reason"]["extra_fingers"]["PASS"], 1)
            self.assertEqual(smoke_rep["labels_file"], "<synthetic-smoke>")

            # 2. UTF-8 BOM CSV + blank row + corrupt image scored as DECODE_ERROR
            img_dir = tmp_p / "imgs"
            img_dir.mkdir()
            Image.fromarray(_make_clean_img().rgb).save(img_dir / "good.png")
            (img_dir / "corrupt.png").write_bytes(b"not-a-valid-png")
            bom_csv = tmp_p / "labels_bom.csv"
            bom_csv.write_text(
                "\ufeffimage,human_label,reason,notes\n"
                "good.png,pass,,ok | note\n"
                "corrupt.png,reject,corrupt,broken header\n"
                ",,,\n",
                encoding="utf-8",
            )
            eval_out = tmp_p / "eval_out"
            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--labels",
                    str(bom_csv),
                    "--images-dir",
                    str(img_dir),
                    "--out",
                    str(eval_out),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
            rep2 = json.loads((eval_out / "prefilter_eval_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep2["metrics"]["total"], 2)
            corrupt_rec = next(r for r in rep2["per_image"] if r["image"] == "corrupt.png")
            self.assertEqual(corrupt_rec["imageseal_status"], "REJECT")
            self.assertEqual(corrupt_rec["imageseal_reason_codes"], ["DECODE_ERROR"])


    def test_v173_suggest_calibrated_thresholds_for_low_key_art_and_edge_cases(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        script = repo_root / "eval" / "eval_prefilter.py"
        env = {"PYTHONPATH": str(repo_root / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            img_dir = tmp_p / "lowkey"
            img_dir.mkdir()
            # 6 intentionally dark/low-key art images (all human_label=pass, 0 rejects)
            rows = []
            for i in range(6):
                arr = np.zeros((512, 512, 3), dtype=np.uint8)
                # 65% pure black shadow + bright textured subject band -> trips default clipping.max_shadow_pct (18%)
                rng = np.random.default_rng(200 + i)
                arr[320:480, 60:450, :] = rng.integers(80, 210, size=(160, 390, 3), dtype=np.uint8)
                fname = f"dark_art_{i:02d}.png"
                from PIL import Image
                Image.fromarray(arr, mode="RGB").save(img_dir / fname)
                rows.append(f"{fname},pass,,low-key art")

            labels = tmp_p / "labels.csv"
            labels.write_text("image,human_label,reason,notes\n" + "\n".join(rows) + "\n", encoding="utf-8")
            out_dir = tmp_p / "eval_out"
            proc = subprocess.run(
                [
                    sys.executable, str(script),
                    "--labels", str(labels),
                    "--images-dir", str(img_dir),
                    "--policy", "t2i_batch_hygiene",
                    "--out", str(out_dir),
                    "--suggest-thresholds",
                    "--max-false-reject", "0.02",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            cal_yaml = out_dir / "calibrated_policy.yaml"
            self.assertTrue(cal_yaml.is_file(), "calibrated_policy.yaml was not emitted")
            from imageseal import load_policy
            cal_pol = load_policy(cal_yaml)
            self.assertGreater(cal_pol.clipping.max_shadow_pct, 50.0)

            # Edge case: < 5 pass samples must gracefully skip calibration with a warning (no crash)
            small_labels = tmp_p / "small.csv"
            small_labels.write_text("image,human_label,reason,notes\n" + "\n".join(rows[:3]) + "\n", encoding="utf-8")
            small_out = tmp_p / "small_out"
            proc_s = subprocess.run(
                [
                    sys.executable, str(script),
                    "--labels", str(small_labels),
                    "--images-dir", str(img_dir),
                    "--policy", "t2i_batch_hygiene",
                    "--out", str(small_out),
                    "--suggest-thresholds",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_s.returncode, 0, proc_s.stderr)
            self.assertFalse((small_out / "calibrated_policy.yaml").exists())
            rep_s = json.loads((small_out / "prefilter_eval_report.json").read_text(encoding="utf-8"))
            self.assertTrue(any("CALIBRATION_SKIPPED" in w for w in rep_s["warnings"]))

if __name__ == "__main__":
    unittest.main()
