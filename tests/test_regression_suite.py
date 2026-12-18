"""Consolidated regression & core feature test suite for Imageseal."""

from __future__ import annotations

import io
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from imageseal import (
    BatchConsistencyGate,
    BatchDeduplicator,
    DecisionEngine,
    FunctionGatePlugin,
    GateResult,
    OCRBox,
    TextGate,
    build_default_registry,
    evaluate_batch,
    load_preset,
    register_vlm_judge,
    run_batch_qa,
)
from imageseal.cli import main as cli_main
from imageseal.comfyui_node import ImagesealBatchGate
from imageseal.gates_l1 import check_border_collage, check_sharpness_blur
from imageseal.io import LoadedImage, PathSecurityError, validate_safe_path
from imageseal.policy import (
    BatchConsistencyGateConfig,
    BlurGateConfig,
    BorderCollageGateConfig,
    NearDuplicateGateConfig,
    TextGateConfig,
    VLMJudgeGateConfig,
)


def _sharp_rgb(seed: int = 0, size: int = 512) -> np.ndarray:
    """Noise-free crisp subject-on-smooth-bg test image passing all L1 gates deterministically for all seeds."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = 75.0 + 90.0 * (yy / max(1, size))
    g = 80.0 + 85.0 * (xx / max(1, size))
    b = 110.0 + 35.0 * np.sin((xx - yy) * 0.02 + seed)
    img = np.stack([r, g, b], axis=-1)
    # Crisp concentric/diagonal subject in center 35% -> >65% of patches smooth (p50 noise ~0), strong Laplacian (>35)
    c0, c1 = int(size * 0.30), int(size * 0.70)
    sub_y, sub_x = yy[c0:c1, c0:c1], xx[c0:c1, c0:c1]
    diag = ((sub_x.astype(np.int32) + sub_y.astype(np.int32) + seed * 7) % 16) < 4
    img[c0:c1, c0:c1][diag] = [230.0, 230.0, 230.0]
    return np.clip(img, 20, 235).astype(np.uint8)

def _loaded(rgb: np.ndarray, name: str = "img.png") -> LoadedImage:
    h, w = rgb.shape[:2]
    return LoadedImage(path=Path(name), rgb=rgb, width=w, height=h, icc_converted=False, fmt="PNG")


class TestConsolidatedRegressionsAndV210(unittest.TestCase):
    def test_v210_border_symmetry_rejects_letterbox_allows_single_edge_sky(self) -> None:
        base = _sharp_rgb(1, 256)
        cfg = BorderCollageGateConfig(enabled=True, max_border_pct=4.0, min_inner_step=12.0, require_symmetric_border=True)
        # Single-edge 6% uniform sky at top only (< 12% extreme threshold) -> PASS under symmetry check
        sky = base.copy()
        sky[:16, :, :] = 220
        res_sky = check_border_collage(_loaded(sky), cfg)
        self.assertEqual(res_sky.status, "PASS")
        self.assertFalse(res_sky.metrics["border_symmetric"])

        # Symmetric top+bottom 6% black letterbox -> REJECT
        lbox = base.copy()
        lbox[:16, :, :] = 0
        lbox[-16:, :, :] = 0
        res_lb = check_border_collage(_loaded(lbox), cfg)
        self.assertEqual(res_lb.status, "REJECT")
        self.assertEqual(res_lb.reason_code, "UNEXPECTED_BORDER")
        self.assertTrue(res_lb.metrics["border_symmetric"])

    def test_v210_text_gate_missing_ocr_fails_closed_to_review_with_stderr_warning(self) -> None:
        img = _loaded(_sharp_rgb(2, 256))
        buf = io.StringIO()
        with patch.object(TextGate, "_run_rapidocr", side_effect=ImportError("no rapidocr")), redirect_stderr(buf):
            res_opt = TextGate(TextGateConfig(enabled=True, required=False)).evaluate(img)
            res_req = TextGate(TextGateConfig(enabled=True, required=True)).evaluate(img)
        self.assertEqual(res_opt.status, "REVIEW")
        self.assertEqual(res_opt.reason_code, "DEPENDENCY_MISSING")
        self.assertEqual(res_req.status, "REJECT")
        self.assertIn("rapidocr-onnxruntime", buf.getvalue())

    def test_v210_text_gate_watermark_garbled_truncated_and_forbid_all(self) -> None:
        img = _loaded(_sharp_rgb(3, 256))
        wm = OCRBox(bbox=(4.0, 4.0, 48.0, 20.0), text="Shutterstock", confidence=0.92)
        r_wm = TextGate(TextGateConfig(enabled=True), ocr_engine=lambda _: [wm]).evaluate(img)
        self.assertEqual(r_wm.status, "REJECT")
        self.assertEqual(r_wm.reason_code, "WATERMARK_DETECTED")

        garb = OCRBox(bbox=(80.0, 80.0, 140.0, 100.0), text="###@@@", confidence=0.60)
        r_gb = TextGate(TextGateConfig(enabled=True, detect_corner_watermark=False), ocr_engine=lambda _: [garb]).evaluate(img)
        self.assertEqual(r_gb.status, "REVIEW")
        self.assertEqual(r_gb.reason_code, "ABNORMAL_TEXT_GARBLED")

        trunc = OCRBox(bbox=(1.0, 100.0, 60.0, 120.0), text="SALE", confidence=0.95)
        r_tr = TextGate(TextGateConfig(enabled=True, detect_corner_watermark=False), ocr_engine=lambda _: [trunc]).evaluate(img)
        self.assertEqual(r_tr.status, "REVIEW")
        self.assertEqual(r_tr.reason_code, "TEXT_EDGE_TRUNCATED")

        clean_txt = OCRBox(bbox=(80.0, 80.0, 140.0, 100.0), text="HELLO", confidence=0.95)
        r_fb = TextGate(TextGateConfig(enabled=True, forbid_all_text=True, detect_corner_watermark=False), ocr_engine=lambda _: [clean_txt]).evaluate(img)
        self.assertEqual(r_fb.status, "REJECT")
        self.assertEqual(r_fb.reason_code, "UNEXPECTED_TEXT")

    def test_v210_vlm_judge_hook_fail_closed_and_injected_execution(self) -> None:
        img = _loaded(_sharp_rgb(4, 512), "a.png")
        pol_rev = replace(load_preset("t2i_batch_hygiene"), vlm_judge=VLMJudgeGateConfig(enabled=True, required=False))
        pol_req = replace(load_preset("t2i_batch_hygiene"), vlm_judge=VLMJudgeGateConfig(enabled=True, required=True))

        buf = io.StringIO()
        with redirect_stderr(buf):
            res_rev = evaluate_batch([img], pol_rev)
            res_req = evaluate_batch([img], pol_req)
        self.assertEqual(res_rev.results[0]["status"], "REVIEW")
        self.assertIn("JUDGE_UNAVAILABLE", res_rev.results[0]["reason_codes"])
        self.assertEqual(res_req.results[0]["status"], "REJECT")
        self.assertIn("JUDGE_UNAVAILABLE", res_req.results[0]["reason_codes"])
        self.assertIn("JUDGE_UNAVAILABLE", buf.getvalue())

        # Injected vlm_judge hook via evaluate_batch(..., vlm_judge=...)
        def fake_judge(ctx):
            return GateResult(gate="vlm_judge", status="REJECT", reason_code="EXTRA_FINGERS", hard_gate=True, message=f"prompt={ctx.prompt}")

        res_inj = evaluate_batch([img], pol_req, prompts="woman waving", vlm_judge=fake_judge)
        self.assertEqual(res_inj.results[0]["status"], "REJECT")
        self.assertIn("EXTRA_FINGERS", res_inj.results[0]["reason_codes"])

        # register_vlm_judge helper on GateRegistry
        reg = register_vlm_judge(build_default_registry(), lambda ctx: GateResult(gate="vlm_judge", status="PASS", hard_gate=True))
        res_reg = evaluate_batch([img], load_preset("t2i_batch_hygiene"), registry=reg)
        self.assertEqual(res_reg.passed, 1)

    def test_v210_cli_prompt_emits_stderr_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir, out_dir = root / "in", root / "out"
            in_dir.mkdir()
            Image.fromarray(_sharp_rgb(5, 512)).save(in_dir / "a.png")
            buf = io.StringIO()
            with redirect_stderr(buf):
                rc = cli_main(["audit", "--input", str(in_dir), "--policy", "t2i_batch_hygiene", "--out", str(out_dir), "--prompt", "red mug"])
            self.assertEqual(rc, 0)
            self.assertIn("--prompt requires an injected external VLM/Judge hook", buf.getvalue())

    def test_recursive_mirror_routing_and_symlink_parent_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir, out_dir = root / "in", root / "out"
            (in_dir / "sub1").mkdir(parents=True)
            (in_dir / "sub2").mkdir(parents=True)
            Image.fromarray(_sharp_rgb(10, 512)).save(in_dir / "sub1" / "same.png")
            Image.fromarray(np.full((512, 512, 3), 128, dtype=np.uint8)).save(in_dir / "sub2" / "same.png")

            res = run_batch_qa(in_dir, out_dir, load_preset("t2i_batch_hygiene"), route_mode="move", recursive=True)
            self.assertEqual(res.passed, 1)
            self.assertEqual(res.rejected, 1)
            self.assertTrue((out_dir / "pass" / "sub1" / "same.png").is_file())
            self.assertTrue((out_dir / "reject" / "sub2" / "same.png").is_file())

            # Symlink parent directory must never copy to reject/
            secret = root / "secret"
            secret.mkdir()
            Image.fromarray(_sharp_rgb(11, 512)).save(secret / "s.png")
            link_sub = in_dir / "sym_sub"
            link_sub.symlink_to(secret, target_is_directory=True)
            with self.assertRaises(PathSecurityError):
                validate_safe_path(link_sub / "s.png", base_dir=in_dir, allow_symlinks=False)
            out2 = root / "out2"
            res_sym = run_batch_qa(link_sub / "s.png", out2, load_preset("t2i_batch_hygiene"), route_mode="copy")
            self.assertEqual(res_sym.results[0]["reason_codes"], ["SYMLINK_NOT_ALLOWED"])
            self.assertIsNone(res_sym.results[0]["routed_to"])

    def test_comfyui_review_routing_and_batch_filtering(self) -> None:
        node = ImagesealBatchGate()
        yaml_txt = """
name: review_test
gates:
  resolution: { enabled: false }
  blur: { enabled: false }
  clipping: { enabled: false }
  flat_frame: { enabled: false }
  noise: { enabled: false }
  border_collage: { enabled: false }
  vlm_judge: { enabled: true, required: false }
"""
        batch = np.stack([_sharp_rgb(1, 64), _sharp_rgb(2, 64)], axis=0).astype(np.float32) / 255.0
        buf = io.StringIO()
        with redirect_stderr(buf):
            _, r_t, _, _, _, p_cnt, r_cnt = node.audit_batch(batch, policy_preset="custom_yaml", custom_policy_yaml=yaml_txt, review_routing="rejected")
            p_t2, _, _, _, _, p_cnt2, r_cnt2 = node.audit_batch(batch, policy_preset="custom_yaml", custom_policy_yaml=yaml_txt, review_routing="passed")
        self.assertEqual((p_cnt, r_cnt), (0, 2))
        self.assertEqual((p_cnt2, r_cnt2), (2, 0))
        self.assertEqual(r_t.shape[0], 2)
        self.assertEqual(p_t2.shape[0], 2)

    def test_plugin_timeout_and_crash_isolation_and_decision_invariants(self) -> None:
        img = _loaded(_sharp_rgb(6, 512))
        from imageseal.plugins import EvalContext
        reg = build_default_registry()
        reg.register(FunctionGatePlugin(name="slow_opt", tier="L3", hard_gate=False, fn=lambda _: (time.sleep(0.15), GateResult(gate="slow_opt", status="PASS"))[1]))
        reg.register(FunctionGatePlugin(name="crash_opt", tier="L3", hard_gate=False, fn=lambda _: 1 / 0))
        ctx = EvalContext(candidate=img, policy=load_preset("t2i_batch_hygiene"), cand_luma=img.rgb.mean(axis=-1).astype(np.float32))
        gates = reg.run_all(ctx, timeout_s=0.04)
        codes = [g.reason_code for g in gates if g.reason_code]
        self.assertIn("PLUGIN_TIMEOUT", codes)
        self.assertIn("PLUGIN_ERROR", codes)

        # Hard-gate REJECT cannot be overridden by high soft score
        out = DecisionEngine().decide([
            GateResult(gate="blur", status="REJECT", reason_code="BLUR_TOO_LOW", hard_gate=True),
            GateResult(gate="aesthetic", status="PASS", hard_gate=False, score=99.0),
        ])
        self.assertEqual(out.status, "REJECT")
        self.assertTrue(out.hard_gate_failed)

    def test_dedup_persistence_and_batch_consistency_small_and_large_cohort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx_p = Path(tmp) / "idx.json"
            d1 = BatchDeduplicator(NearDuplicateGateConfig(enabled=True, max_hamming_distance=4))
            img = _loaded(_sharp_rgb(7, 256), "a.png")
            self.assertEqual(d1.check_and_register(0, "a.png", img).status, "PASS")
            d1.save_index(idx_p)
            d2 = BatchDeduplicator(NearDuplicateGateConfig(enabled=True, max_hamming_distance=4))
            d2.load_index(idx_p)
            r_dup = d2.check_and_register(1, "b.png", img)
            self.assertEqual(r_dup.status, "REJECT")
            self.assertEqual(r_dup.reason_code, "NEAR_DUPLICATE")

        # Small-batch protection (< min_batch_size) -> SKIPPED(BATCH_TOO_SMALL)
        bc = BatchConsistencyGate(BatchConsistencyGateConfig(enabled=True, min_batch_size=3))
        sigs = [bc.extract_signature(_loaded(_sharp_rgb(i, 128), f"{i}.png")) for i in range(2)]
        r_small = bc.evaluate_cohort(sigs)
        self.assertTrue(all(r.reason_code == "BATCH_TOO_SMALL" for r in r_small))

        # Large cohort (N=18 > 16) exercises O(N log N) precompute_cohort path
        big_sigs = [bc.extract_signature(_loaded(_sharp_rgb(i + 1, 128), f"{i}.png")) for i in range(18)]
        r_big = bc.evaluate_cohort(big_sigs)
        self.assertEqual(len(r_big), 18)
        self.assertTrue(all(r.status == "PASS" for r in r_big))

    def test_blur_normalize_size_prevents_2k_false_reject(self) -> None:
        # 1024x1024 crisp textured image passes at normalize_size=512
        img_hi = _loaded(_sharp_rgb(8, 1024))
        res = check_sharpness_blur(img_hi, BlurGateConfig(enabled=True, min_laplacian_var=15.0, normalize_size=512))
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.metrics["normalized_to"], 512)

    def test_v212_clipping_and_immerkaer_numerical_equivalence(self) -> None:
        from imageseal.gates_l1 import _immerkaer_patch_sigma, check_exposure_clipping
        from imageseal.policy import ClippingGateConfig

        rng = np.random.default_rng(2026)
        rgb = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        img = _loaded(rgb, "eq.png")
        cfg = ClippingGateConfig(enabled=True, highlight_threshold=250, shadow_threshold=5)

        r_full = check_exposure_clipping(img, cfg)
        flat = rgb.reshape(-1, 3)
        ref_hi = round(100.0 * float(np.count_nonzero(flat.min(axis=-1) >= 250)) / float(flat.shape[0]), 3)
        ref_lo = round(100.0 * float(np.count_nonzero(flat.max(axis=-1) <= 5)) / float(flat.shape[0]), 3)
        self.assertEqual(r_full.metrics["highlight_clip_pct"], ref_hi)
        self.assertEqual(r_full.metrics["shadow_crush_pct"], ref_lo)

        mask = np.zeros((256, 256), dtype=bool)
        mask[64:192, 64:192] = True
        r_lock = check_exposure_clipping(img, replace(cfg, scope="locked_only"), mask=mask)
        lpx = rgb[~mask]
        self.assertEqual(r_lock.metrics["highlight_clip_pct"], round(100.0 * float(np.count_nonzero(lpx.min(axis=-1) >= 250)) / float(lpx.shape[0]), 3))
        self.assertEqual(r_lock.metrics["shadow_crush_pct"], round(100.0 * float(np.count_nonzero(lpx.max(axis=-1) <= 5)) / float(lpx.shape[0]), 3))

        gray = rgb.mean(axis=-1).astype(np.float32)
        p_sig, g_sig = _immerkaer_patch_sigma(gray, gray, 50.0)
        g64 = gray.astype(np.float64)
        resp9 = (
            g64[:-2, :-2] - 2.0 * g64[:-2, 1:-1] + g64[:-2, 2:]
            - 2.0 * g64[1:-1, :-2] + 4.0 * g64[1:-1, 1:-1] - 2.0 * g64[1:-1, 2:]
            + g64[2:, :-2] - 2.0 * g64[2:, 1:-1] + g64[2:, 2:]
        )
        ref_global = float(np.mean(np.abs(resp9)) * (np.sqrt(np.pi / 2.0) / 6.0))
        self.assertLess(abs(g_sig - ref_global), 1e-4)
        self.assertGreater(p_sig, 0.0)

    def test_v212_atomic_write_text_and_dedup_missing_lock_warning(self) -> None:
        from imageseal import dedup as dedup_mod
        from imageseal.io import atomic_write_text

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sub" / "out.txt"
            atomic_write_text(target, "hello-v212\n")
            self.assertEqual(target.read_text(encoding="utf-8"), "hello-v212\n")
            self.assertEqual(os.stat(target).st_mode & 0o777, 0o644)

            buf = io.StringIO()
            with patch.object(dedup_mod, "_fcntl", None), patch.object(dedup_mod, "_msvcrt", None), patch.object(dedup_mod, "_LOCK_WARNED", False):
                with redirect_stderr(buf):
                    with dedup_mod._index_file_lock(Path(tmp) / "idx.json"):
                        pass
            self.assertIn("file locking is available", buf.getvalue())

if __name__ == "__main__":
    unittest.main()
