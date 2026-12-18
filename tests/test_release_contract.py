"""Imageseal Goldfish Blind-Review Sealing & Coverage Expansion Tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import imageseal
from imageseal.cli import main as cli_main
from imageseal.comfyui_node import ImagesealBatchGate, _float_to_uint8_rgb, _to_numpy_batch
from imageseal.decision import DecisionEngine
from imageseal.dedup import BatchDeduplicator, compute_phash
from imageseal.gates_l1 import (
    GateResult,
    _binary_erode,
    _box_sum_2d,
    check_color_cast,
    check_edge_fringe,
    check_mask_lock,
    check_resolution_and_aspect,
    check_transparent_bg,
)
from imageseal.gates_l2 import ONNXEmbeddingGate
from imageseal.gates_text import TextGate
from imageseal.io import LoadedImage, PathSecurityError, _normalize_high_bit_depth
from imageseal.plugins import FunctionGatePlugin, build_default_registry, register_vlm_judge
from imageseal.policy import (
    ColorCastGateConfig,
    EdgeFringeGateConfig,
    MaskLockGateConfig,
    NearDuplicateGateConfig,
    ONNXEmbeddingConfig,
    PolicyError,
    ResolutionGateConfig,
    TextGateConfig,
    TransparentBgGateConfig,
    VLMJudgeGateConfig,
    list_presets,
    load_policy_text,
    load_preset,
)
from imageseal.runner import _classify_manifest_action, evaluate_batch, evaluate_image, run_batch_qa


def _crisp_rgb(h: int = 512, w: int = 512, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    rad = np.hypot(xx - w / 2.0, yy - h / 2.0)
    rings = 38.0 * np.sin(rad / 2.6) + 22.0 * np.cos((xx - yy) / 5.5)
    r = np.clip(92 + 0.18 * xx + rings + rng.integers(-1, 2, (h, w)), 20, 235)
    g = np.clip(108 + 0.14 * yy + rings + rng.integers(-1, 2, (h, w)), 20, 235)
    b = np.clip(124 + 0.12 * (w - xx) + rings + rng.integers(-1, 2, (h, w)), 20, 235)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _crisp_img(name: str = "clean.png", seed: int = 1, h: int = 512, w: int = 512) -> LoadedImage:
    rgb = _crisp_rgb(h, w, seed)
    return LoadedImage(path=Path(name), rgb=rgb, width=w, height=h, icc_converted=False, fmt="PNG")


class TestV213Sealing(unittest.TestCase):
    # --- 7 Blocker Regressions ---

    def test_b1_register_vlm_judge_not_shadowed_and_daemon_timeout(self) -> None:
        reg = build_default_registry()
        called = []

        def _custom_vlm(ctx):
            called.append(ctx.candidate.path.name)
            return GateResult(gate="vlm_judge", status="PASS", hard_gate=True, message="VLM OK")

        register_vlm_judge(reg, _custom_vlm)
        pol = replace(load_preset("t2i_batch_hygiene"), vlm_judge=VLMJudgeGateConfig(enabled=True, required=True))
        res = evaluate_batch([_crisp_img("vlm.png")], pol, registry=reg)
        self.assertEqual(called, ["vlm.png"])
        self.assertEqual(res.passed, 1)

        # Verify timeout does not hang caller
        reg2 = build_default_registry()
        reg2.register(
            FunctionGatePlugin(
                name="hang_opt",
                tier="L2",
                hard_gate=False,
                fn=lambda ctx: (time.sleep(0.5), GateResult(gate="hang_opt", status="PASS"))[1],
            )
        )
        pol2 = load_preset("t2i_batch_hygiene")
        t0 = time.perf_counter()
        gates2 = evaluate_image(_crisp_img("t.png"), pol2, registry=reg2, extra={"plugin_timeout_s": 0.03})
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.40)
        hang_res = [g for g in gates2 if g.gate == "hang_opt"][0]
        self.assertEqual(hang_res.status, "REVIEW")
        self.assertEqual(hang_res.reason_code, "PLUGIN_TIMEOUT")

    def test_b2_watermark_fail_closed_not_bypassed_by_custom_plugin_and_nan_score_filtered(self) -> None:
        pol = replace(
            load_preset("t2i_batch_hygiene"),
            hard_gate_rules={"forbid_corner_watermarks": True},
        )
        eng = DecisionEngine()
        # Custom plugin PASS must NOT satisfy watermark check when text gate didn't run
        out = eng.decide(
            [
                GateResult(gate="resolution", status="PASS", hard_gate=False, score=float("nan"), confidence=float("inf")),
                GateResult(gate="custom_vlm", status="PASS", hard_gate=False, score=0.9, confidence=0.8),
            ],
            policy=pol,
        )
        self.assertEqual(out.status, "REVIEW")
        self.assertIn("WATERMARK_CHECK_UNAVAILABLE", out.reason_codes)
        self.assertEqual(out.quality_score, 0.9)
        self.assertEqual(out.confidence, 0.8)

    def test_b3_version_clean(self) -> None:
        self.assertEqual(imageseal.__version__, "1.7.2")

    def test_b4_examples_run_demo_out_flag(self) -> None:
        demo_py = Path(__file__).resolve().parents[1] / "examples" / "run_demo.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo_out"
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
            proc = subprocess.run(
                [sys.executable, str(demo_py), "--out", str(out_dir)],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["passed"], 1)
            self.assertEqual(payload["rejected"], 2)
            self.assertTrue((out_dir / "qa_report.json").is_file())

    def test_b5_creative_art_zero_weight_l1(self) -> None:
        pol = load_preset("creative_art")
        self.assertFalse(pol.text.enabled)
        presets = list_presets()
        self.assertNotIn("text", presets["creative_art"]["enabled_gates"])

    def test_b6_dedup_symlink_parent_and_lock_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_dir = root / "real"
            real_dir.mkdir()
            link_dir = root / "link_dir"
            os.symlink(real_dir, link_dir)

            dedup = BatchDeduplicator(NearDuplicateGateConfig(enabled=True))
            # Symlink parent directory with base_dir=None must be rejected
            with self.assertRaises(PathSecurityError):
                dedup.save_index(link_dir / "idx.json")

            # Symlink .lock file must be rejected
            idx_path = real_dir / "idx.json"
            target_file = root / "victim.txt"
            target_file.write_text("keep", encoding="utf-8")
            os.symlink(target_file, real_dir / ".idx.json.lock")
            with self.assertRaises(PathSecurityError):
                dedup.save_index(idx_path, base_dir=real_dir)

    def test_b7_route_file_preserves_src_in_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            pass_dir = out_dir / "pass"
            pass_dir.mkdir(parents=True)
            # Place a flat (REJECT) image inside out/pass/ and audit it into out/
            src_img = pass_dir / "flat.png"
            Image.fromarray(np.full((512, 512, 3), 128, dtype=np.uint8)).save(src_img)
            summary = run_batch_qa(src_img, out_dir, load_preset("t2i_batch_hygiene"), route_mode="copy")
            self.assertEqual(summary.rejected, 1)
            self.assertTrue(src_img.is_file(), "Source file in out/pass must not be destroyed in copy mode")
            self.assertTrue((out_dir / "reject" / "flat.png").is_file())

    # --- Core Majors Regressions ---

    def test_m1_box_sum_2d_float64_2k_precision(self) -> None:
        arr = np.full((2048, 2048), 100.0, dtype=np.float32)
        res = _box_sum_2d(arr, radius=3)
        expected = 100.0 * 49.0
        # Bottom-right interior corner where float32 cumsum suffers catastrophic cancellation
        err = float(np.max(np.abs(res[10:-10, 10:-10] - expected)))
        self.assertLess(err, 1e-6)

    def test_m2_binary_erode_matches_iterative_exact(self) -> None:
        rng = np.random.default_rng(7)
        mask = rng.random((64, 64)) > 0.25
        for radius in (0, 1, 3):
            ref = mask.copy()
            for _ in range(radius):
                nxt = np.zeros_like(ref, dtype=bool)
                nxt[1:-1, 1:-1] = (
                    ref[:-2, :-2] & ref[:-2, 1:-1] & ref[:-2, 2:]
                    & ref[1:-1, :-2] & ref[1:-1, 1:-1] & ref[1:-1, 2:]
                    & ref[2:, :-2] & ref[2:, 1:-1] & ref[2:, 2:]
                )
                ref = nxt
            np.testing.assert_array_equal(_binary_erode(mask, radius), ref)

    def test_m3_tensor_reference_cache_isolated_from_cwd_file(self) -> None:
        gate = ONNXEmbeddingGate(ONNXEmbeddingConfig(enabled=False))
        calls = []

        def _fake_embed(img: LoadedImage) -> np.ndarray:
            calls.append(int(img.rgb[0, 0, 0]))
            v = np.array([float(img.rgb[0, 0, 0]) + 1.0, 1.0], dtype=np.float32)
            return v / np.linalg.norm(v)

        gate._embed = _fake_embed  # type: ignore[method-assign]
        with tempfile.TemporaryDirectory() as tmp:
            cwd_orig = os.getcwd()
            os.chdir(tmp)
            try:
                # Create a real reference_0000.png in CWD to attempt cache collision
                Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save("reference_0000.png")
                ref1 = LoadedImage(Path("reference_0000.png"), np.full((32, 32, 3), 10, dtype=np.uint8), 32, 32, False, "TENSOR")
                ref2 = LoadedImage(Path("reference_0000.png"), np.full((32, 32, 3), 200, dtype=np.uint8), 32, 32, False, "TENSOR")
                e1 = gate._embed_reference_cached(ref1)
                e2 = gate._embed_reference_cached(ref2)
                self.assertEqual(calls, [10, 200])
                self.assertFalse(np.allclose(e1, e2))
            finally:
                os.chdir(cwd_orig)

    def test_m4_gates_text_runtime_exception_fail_closed(self) -> None:
        img = _crisp_img()

        def _boom(_img: LoadedImage):
            raise RuntimeError("OCR crash")

        g_opt = TextGate(TextGateConfig(enabled=True, required=False), ocr_engine=_boom)
        r_opt = g_opt.evaluate(img)
        self.assertEqual(r_opt.status, "REVIEW")
        self.assertEqual(r_opt.reason_code, "OCR_ERROR")

        g_req = TextGate(TextGateConfig(enabled=True, required=True), ocr_engine=_boom)
        r_req = g_req.evaluate(img)
        self.assertEqual(r_req.status, "REJECT")
        self.assertEqual(r_req.reason_code, "OCR_ERROR")

    def test_m5_comfyui_nan_alpha_uint16_ref_batch_and_mask_semantics(self) -> None:
        # NaN in alpha increments nan_count
        frame = np.full((16, 16, 4), 0.5, dtype=np.float32)
        frame[0, 0, 3] = np.nan
        _, _, nan_cnt = _float_to_uint8_rgb(frame)
        self.assertEqual(nan_cnt, 1)

        # uint16 scales via >> 8
        u16 = np.full((8, 8, 3), 65535, dtype=np.uint16)
        u8, _, _ = _float_to_uint8_rgb(u16)
        self.assertEqual(int(u8[0, 0, 0]), 255)

        # 0-dim tensor rejected
        with self.assertRaises(ValueError):
            _to_numpy_batch(np.zeros((1, 0, 16, 3), dtype=np.float32))

        node = ImagesealBatchGate()
        imgs = np.full((2, 64, 64, 3), 0.5, dtype=np.float32)
        # Mismatched reference_image batch size (3 != 1 and 3 != 2)
        with self.assertRaises(ValueError):
            node.audit_batch(imgs, reference_image=np.full((3, 64, 64, 3), 0.5, dtype=np.float32))
        # Invalid mask_semantics
        with self.assertRaises(ValueError):
            node.audit_batch(imgs, mask_semantics="bad_mode")

    def test_m6_policy_nullable_normalize_size_and_cross_field_bounds(self) -> None:
        pol = load_policy_text(
            "name: test_null\nversion: '2.0'\ngates:\n  blur:\n    enabled: true\n    normalize_size: null\n"
        )
        self.assertIsNone(pol.blur.normalize_size)

        with self.assertRaises(PolicyError):
            load_policy_text("name: bad_mean\nversion: '2.0'\ngates:\n  onnx_embedding:\n    mean: null\n")
        with self.assertRaises(PolicyError):
            load_policy_text(
                "name: bad_ssim\nversion: '2.0'\ngates:\n  windowed_ssim:\n    min_window_ssim: 0.95\n    min_mean_ssim: 0.90\n"
            )
        with self.assertRaises(PolicyError):
            load_policy_text(
                "name: bad_txt\nversion: '2.0'\ngates:\n  text:\n    min_text_conf: 0.8\n    review_conf_low: 0.5\n"
            )

    def test_m7_dedup_reload_merge_and_prune_recent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "dedup.json"
            img1 = _crisp_img("one.png", seed=1)
            img2 = _crisp_img("two.png", seed=2)
            # Flip channels on img2 so dHash differs
            img2 = LoadedImage(img2.path, np.rot90(img2.rgb), img2.width, img2.height, False, "PNG")

            d1 = BatchDeduplicator(NearDuplicateGateConfig(enabled=True))
            d1.check_and_register(0, "one.png", img1, accept_if_unique=True)
            d1.save_index(idx_path, base_dir=Path(tmp))

            # Separate process/deduplicator saves img2 without prior load_index -> reload-merge preserves img1
            d2 = BatchDeduplicator(NearDuplicateGateConfig(enabled=True))
            d2.check_and_register(0, "two.png", img2, accept_if_unique=True)
            d2.save_index(idx_path, base_dir=Path(tmp))

            data = json.loads(idx_path.read_text(encoding="utf-8"))
            labels = {row["file_label"] for row in data["entries"]}
            self.assertEqual(labels, {"one.png", "two.png"})

            # Prune only recent entries (start_pos=1) leaves historical entry 0 intact
            d3 = BatchDeduplicator(NearDuplicateGateConfig(enabled=True))
            d3.load_index(idx_path, base_dir=Path(tmp))
            start = len(d3.store.entries)
            d3.check_and_register(0, "three.png", _crisp_img("three.png", seed=9), accept_if_unique=True)
            d3.prune_recent_indices({0}, start_pos=start)
            self.assertEqual(len(d3.store.entries), start)

    def test_m8_runner_workers_validation_and_fix_config_codes(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_batch([_crisp_img()], load_preset("t2i_batch_hygiene"), workers=0)
        for code in ("DEPENDENCY_MISSING", "JUDGE_UNAVAILABLE", "WATERMARK_CHECK_UNAVAILABLE", "PLUGIN_ERROR", "PLUGIN_TIMEOUT"):
            self.assertEqual(_classify_manifest_action([code], "REJECT"), "fix_config")

    def test_m9_zero_dim_image_and_1d_mask_guards(self) -> None:
        empty = LoadedImage(Path("empty.png"), np.zeros((0, 0, 3), dtype=np.uint8), 0, 0, False, "PNG")
        res = check_resolution_and_aspect(empty, ResolutionGateConfig(enabled=True))
        self.assertEqual(res.status, "REJECT")
        self.assertEqual(res.reason_code, "RESOLUTION_TOO_LOW")

        img = _crisp_img(h=32, w=32)
        bad_mask = np.zeros((32,), dtype=bool)
        mres = check_mask_lock(img, img, bad_mask, MaskLockGateConfig(enabled=True))
        self.assertEqual(mres.status, "REJECT")
        self.assertEqual(mres.reason_code, "INVALID_MASK")

    def test_m10_signed_16bit_grayscale(self) -> None:
        class _FakeI16S:
            mode = "I;16S"
            def __init__(self, data: np.ndarray) -> None:
                self._data = data
            def __array__(self, dtype=None):
                return np.asarray(self._data, dtype=dtype)

        arr = np.array([[-32768, 0], [16384, 32767]], dtype=np.int16)
        out_img, nan_cnt = _normalize_high_bit_depth(_FakeI16S(arr))  # type: ignore[arg-type]
        self.assertEqual(nan_cnt, 0)
        out_arr = np.asarray(out_img)
        self.assertEqual(int(out_arr[0, 0]), 0)
        self.assertEqual(int(out_arr[1, 1]), 255)

    # --- Previously 0%-Covered Branch Tests ---

    def test_cov_color_cast_and_dead_channel(self) -> None:
        dead_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        dead_rgb[:, :, 0] = np.arange(64, dtype=np.uint8)[None, :] * 3
        dead_rgb[:, :, 1] = np.arange(64, dtype=np.uint8)[:, None] * 3
        # Blue channel stuck at 0 -> DEAD_COLOR_CHANNEL
        dead_img = LoadedImage(Path("dead.png"), dead_rgb, 64, 64, False, "PNG")
        r1 = check_color_cast(dead_img, ColorCastGateConfig(enabled=True, min_channel_std=5.0))
        self.assertEqual(r1.status, "REJECT")
        self.assertEqual(r1.reason_code, "DEAD_COLOR_CHANNEL")

        # Extreme red tint -> SEVERE_COLOR_CAST
        rng = np.random.default_rng(4)
        tint_rgb = np.stack(
            [
                np.clip(220 + rng.integers(-15, 16, (64, 64)), 0, 255),
                np.clip(40 + rng.integers(-15, 16, (64, 64)), 0, 255),
                np.clip(40 + rng.integers(-15, 16, (64, 64)), 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        tint_img = LoadedImage(Path("tint.png"), tint_rgb, 64, 64, False, "PNG")
        r2 = check_color_cast(tint_img, ColorCastGateConfig(enabled=True, max_channel_imbalance=50.0))
        self.assertEqual(r2.status, "REJECT")
        self.assertEqual(r2.reason_code, "SEVERE_COLOR_CAST")

    def test_cov_transparent_bg_and_dark_fringe(self) -> None:
        no_alpha = _crisp_img(h=32, w=32)
        r_miss = check_transparent_bg(no_alpha, TransparentBgGateConfig(enabled=True, require_alpha=True))
        self.assertEqual(r_miss.reason_code, "ALPHA_MISSING")

        empty_a = LoadedImage(Path("ea.png"), np.zeros((32, 32, 3), dtype=np.uint8), 32, 32, False, "PNG", alpha=np.zeros((32, 32), dtype=np.uint8))
        r_empty = check_transparent_bg(empty_a, TransparentBgGateConfig(enabled=True, require_alpha=True))
        self.assertEqual(r_empty.reason_code, "EMPTY_ALPHA")

        # Dark fringe around bright foreground on bright background
        rgb = np.full((64, 64, 3), 220, dtype=np.uint8)
        mask = np.ones((64, 64), dtype=bool)  # True = editable bg, False = locked fg
        mask[16:48, 16:48] = False
        # Paint 2px black halo on boundary
        rgb[14:18, 14:50] = 5
        rgb[46:50, 14:50] = 5
        rgb[14:50, 14:18] = 5
        rgb[14:50, 46:50] = 5
        fringe_img = LoadedImage(Path("fringe.png"), rgb, 64, 64, False, "PNG")
        r_fringe = check_edge_fringe(
            fringe_img,
            mask,
            EdgeFringeGateConfig(enabled=True, detect_dark_fringe=True, max_dark_fringe_luma=30.0, luma_spike_threshold=40.0, max_fringe_pct=5.0),
        )
        self.assertEqual(r_fringe.status, "REJECT")
        self.assertEqual(r_fringe.reason_code, "EDGE_DARK_FRINGE")

    def test_cov_dedup_phash_ssim_and_whitelist(self) -> None:
        img = _crisp_img("hero_orig.png", seed=3)
        ph = compute_phash(img)
        self.assertIsInstance(ph, int)
        dedup = BatchDeduplicator(
            NearDuplicateGateConfig(
                enabled=True,
                use_phash=True,
                ssim_verify_threshold=0.90,
                whitelist_patterns=("*orig*",),
            )
        )
        r1 = dedup.check_and_register(0, "hero_orig.png", img, accept_if_unique=True)
        self.assertEqual(r1.status, "PASS")
        # Duplicate with whitelisted filename bypasses rejection
        r2 = dedup.check_and_register(1, "copy_orig.png", img, accept_if_unique=True)
        self.assertEqual(r2.status, "PASS")
        # Non-whitelisted duplicate caught via pHash + SSIM verification
        r3 = dedup.check_and_register(2, "copy_dup.png", img, accept_if_unique=True)
        self.assertEqual(r3.status, "REJECT")
        self.assertEqual(r3.reason_code, "NEAR_DUPLICATE")

    def test_cov_cli_and_workers_and_symlink_route(self) -> None:
        self.assertEqual(cli_main(["list-presets"]), 0)
        self.assertEqual(cli_main(["show-preset", "t2i_batch_hygiene"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "in"
            in_dir.mkdir()
            Image.fromarray(_crisp_rgb(512, 512, 1)).save(in_dir / "a.png")
            yy, xx = np.mgrid[0:512, 0:512]
            rad2 = np.hypot(xx - 120.0, yy - 380.0)
            rings2 = 38.0 * np.sin(rad2 / 2.6) + 22.0 * np.cos((xx + yy) / 5.5)
            b_rgb = np.stack([
                np.clip(185 - 0.18 * xx + rings2, 20, 235),
                np.clip(125 - 0.14 * yy + rings2, 20, 235),
                np.clip(90 + 0.14 * xx + rings2, 20, 235),
            ], axis=-1).astype(np.uint8)
            Image.fromarray(b_rgb).save(in_dir / "b.png")
            out_dir = root / "out"
            rc = cli_main(
                [
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "t2i_batch_hygiene",
                    "--out", str(out_dir),
                    "--workers", "2",
                    "--route", "symlink",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "pass" / "a.png").is_symlink())

            # --fail-on-review exits 2 when a REVIEW occurs (e.g. social_media_content without OCR)
            rc_rev = cli_main(
                [
                    "audit",
                    "--input", str(in_dir / "a.png"),
                    "--policy", "social_media_content",
                    "--out", str(root / "out_rev"),
                    "--fail-on-review",
                ]
            )
            self.assertEqual(rc_rev, 2)

    def test_cov_decision_review_rules(self) -> None:
        pol = replace(load_preset("t2i_batch_hygiene"), review_rules={"composition_deviation_to_review": False})
        out = DecisionEngine().decide(
            [GateResult(gate="batch_consistency", status="REVIEW", reason_code="BATCH_COMPOSITION_DEVIATION", hard_gate=False)],
            policy=pol,
        )
        self.assertEqual(out.status, "PASS")


if __name__ == "__main__":
    unittest.main()
