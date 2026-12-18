"""Regression tests for Imageseal Imageseal sealing patch (7 Blockers + 6 core Majors)."""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from imageseal.comfyui_node import ImagesealBatchGate
from imageseal.decision import DecisionEngine
from imageseal.dedup import BatchDeduplicator, DedupSignature
from imageseal.gates_batch import BatchConsistencyGate
from imageseal.gates_l1 import GateResult, check_sharpness_blur
from imageseal.gates_text import OCRBox, TextGate
from imageseal.io import LoadedImage, PathSecurityError, validate_safe_path
from imageseal.policy import (
    BatchConsistencyGateConfig,
    BlurGateConfig,
    NearDuplicateGateConfig,
    PolicyError,
    TextGateConfig,
    load_policy_text,
)
from imageseal.runner import evaluate_batch, run_batch_qa


def _make_loaded(arr: np.ndarray, name: str = "img.png", alpha: np.ndarray | None = None) -> LoadedImage:
    h, w = arr.shape[:2]
    return LoadedImage(
        path=Path(name),
        rgb=arr.astype(np.uint8),
        width=w,
        height=h,
        icc_converted=False,
        fmt="PNG",
        alpha=alpha,
    )


def _textured_rgb(h: int, w: int, color: tuple[int, int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), dtype=np.int16)
    base[:, :, 0] = color[0]
    base[:, :, 1] = color[1]
    base[:, :, 2] = color[2]
    # Sharp grid + gentle texture so it passes blur, flat_frame, and noise gates
    yy, xx = np.mgrid[0:h, 0:w]
    pattern = (((xx // 16) + (yy // 16)) % 2) * 35
    jitter = rng.integers(-6, 7, size=(h, w, 1))
    arr = np.clip(base + pattern[:, :, None] + jitter, 15, 240).astype(np.uint8)
    return arr


class TestV201SealingFixes(unittest.TestCase):
    def test_blocker1_symlinked_base_dir_allows_regular_files_blocks_inner_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_dir = root / "real_data"
            real_dir.mkdir()
            link_dir = root / "linked_data"
            os.symlink(real_dir, link_dir)

            img_path = link_dir / "sample.png"
            Image.fromarray(_textured_rgb(128, 128, (120, 140, 160), 1)).save(img_path)

            # Regular file inside a symlinked base_dir (like macOS /tmp -> /private/tmp) MUST pass
            validated = validate_safe_path(img_path, base_dir=link_dir, allow_symlinks=False)
            self.assertEqual(validated, img_path)

            # Symlinked subdirectory inside base_dir MUST still be rejected
            sub_target = root / "outside"
            sub_target.mkdir()
            evil_sub = real_dir / "evil_sub"
            os.symlink(sub_target, evil_sub)
            evil_file = link_dir / "evil_sub" / "x.png"
            Image.fromarray(_textured_rgb(64, 64, (100, 100, 100), 2)).save(sub_target / "x.png")
            with self.assertRaises(PathSecurityError):
                validate_safe_path(evil_file, base_dir=link_dir, allow_symlinks=False)

    def test_blocker2_comfyui_requirements_includes_imageseal(self) -> None:
        req_path = Path(__file__).resolve().parents[1] / "comfyui" / "imageseal_batch_gate" / "requirements.txt"
        content = req_path.read_text(encoding="utf-8")
        self.assertIn("imageseal>=", content)

    def test_blocker3_blur_locked_only_no_seam_leak_with_normalize_and_denoise(self) -> None:
        # 1024x1024 image: locked center (256..768) is completely flat/blurry,
        # edited outer ring is max-contrast 1px checkerboard.
        h, w = 1024, 1024
        yy, xx = np.mgrid[0:h, 0:w]
        checker = (((xx + yy) % 2) * 255).astype(np.uint8)
        rgb = np.stack([checker, checker, checker], axis=-1)
        # Editable mask = True outside center, False (locked) inside center
        editable_mask = np.ones((h, w), dtype=bool)
        editable_mask[256:768, 256:768] = False
        rgb[256:768, 256:768, :] = 128  # completely flat/blurry SKU

        cfg = BlurGateConfig(
            enabled=True,
            min_laplacian_var=15.0,
            scope="locked_only",
            normalize_size=512,
            denoise_before_laplacian=True,
        )
        res = check_sharpness_blur(_make_loaded(rgb), cfg, mask=editable_mask)
        self.assertEqual(res.status, "REJECT")
        self.assertEqual(res.reason_code, "BLUR_TOO_LOW")
        self.assertLess(float(res.metrics["laplacian_var"]), 0.5)

    def test_blocker4_index_path_traversal_and_symlink_blocked(self) -> None:
        yaml_bad = """
name: bad_index
gates:
  near_duplicate:
    enabled: true
    index_path: "../../escape.json"
"""
        with self.assertRaises(PolicyError):
            load_policy_text(yaml_bad)

        dedup = BatchDeduplicator(NearDuplicateGateConfig(enabled=True))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "real.json"
            target.write_text("{}", encoding="utf-8")
            link = root / "link.json"
            os.symlink(target, link)
            with self.assertRaises(PathSecurityError):
                dedup.save_index(link)
            with self.assertRaises(PathSecurityError):
                dedup.load_index(link)

    def test_blocker5_dedup_runs_before_batch_consistency(self) -> None:
        # 6 identical bright-red mode-collapsed frames + 4 distinct cool-blue frames.
        # Because dedup runs first, only 1 red frame enters batch_consistency cohort alongside 4 blue frames,
        # so the blue frames form the majority and MUST NOT be rejected as BATCH_COLOR_OUTLIER.
        policy = load_policy_text(
            """
name: dedup_before_bc
gates:
  resolution: { enabled: false }
  blur: { enabled: false }
  clipping: { enabled: false }
  flat_frame: { enabled: false }
  noise: { enabled: false }
  border_collage: { enabled: false }
  near_duplicate:
    enabled: true
    max_hamming_distance: 5
  batch_consistency:
    enabled: true
    min_batch_size: 3
    max_color_histogram_dist: 0.40
    min_color_outlier_dist: 0.15
    outlier_z_threshold: 2.0
hard_gate_rules:
  require_batch_color_coherence: true
"""
        )
        red = _textured_rgb(128, 128, (220, 40, 40), seed=10)
        yy, xx = np.mgrid[0:128, 0:128]
        blues = []
        for i in range(4):
            b = np.zeros((128, 128, 3), dtype=np.int16)
            b[:, :, 0], b[:, :, 1], b[:, :, 2] = 40, 92, 200
            if i == 0:
                pat = ((xx // 12) % 2) * 40
            elif i == 1:
                pat = ((yy // 12) % 2) * 40
            elif i == 2:
                pat = (((xx + yy) // 18) % 2) * 40
            else:
                pat = (((xx - yy) // 14) % 2) * 40
            blues.append(np.clip(b + pat[:, :, None], 15, 240).astype(np.uint8))
        cands = [_make_loaded(red, f"red_{i}.png") for i in range(6)] + [
            _make_loaded(b, f"blue_{i}.png") for i, b in enumerate(blues)
        ]
        res = evaluate_batch(cands, policy)
        # Indices 1..5 are NEAR_DUPLICATE; indices 6..9 (the 4 blue frames) must all PASS!
        for blue_idx in range(6, 10):
            self.assertEqual(
                res.results[blue_idx]["status"],
                "PASS",
                f"Blue frame {blue_idx} should PASS, got {res.results[blue_idx]['reason_codes']}",
            )
        for dup_idx in range(1, 6):
            self.assertIn("NEAR_DUPLICATE", res.results[dup_idx]["reason_codes"])

    def test_blocker6_batch_consistency_extract_signature_handles_value_error_and_nan(self) -> None:
        img = _make_loaded(_textured_rgb(64, 64, (100, 120, 140), 5))

        def _raise_val(_: LoadedImage) -> np.ndarray:
            raise ValueError("bad ONNX output shape")

        gate_err = BatchConsistencyGate(BatchConsistencyGateConfig(enabled=True), embedding_encoder=_raise_val)
        sig_err = gate_err.extract_signature(img)
        self.assertIsNone(sig_err.embedding)
        self.assertEqual(sig_err.embedding_status, "MODEL_UNAVAILABLE")

        def _return_nan(_: LoadedImage) -> np.ndarray:
            return np.array([1.0, np.nan, 0.0], dtype=np.float32)

        gate_nan = BatchConsistencyGate(BatchConsistencyGateConfig(enabled=True), embedding_encoder=_return_nan)
        sig_nan = gate_nan.extract_signature(img)
        self.assertIsNone(sig_nan.embedding)
        self.assertEqual(sig_nan.embedding_status, "MODEL_UNAVAILABLE")

    def test_blocker7a_watermark_enforced_fails_closed_when_text_disabled(self) -> None:
        policy = load_policy_text(
            """
name: wm_enforced_no_text
gates:
  text: { enabled: false }
hard_gate_rules:
  forbid_corner_watermarks: true
"""
        )
        outcome = DecisionEngine().decide([GateResult(gate="blur", status="PASS")], policy=policy)
        self.assertEqual(outcome.status, "REVIEW")
        self.assertIn("WATERMARK_CHECK_UNAVAILABLE", outcome.reason_codes)

    def test_blocker7b_review_frame_does_not_poison_dedup_index(self) -> None:
        # Policy with watermark enforced + text disabled -> every frame pre-decides as REVIEW.
        # Two identical frames must NOT trigger NEAR_DUPLICATE on frame 1 because frame 0 was REVIEW, not PASS.
        policy = load_policy_text(
            """
name: review_no_poison
gates:
  resolution: { enabled: false }
  blur: { enabled: false }
  clipping: { enabled: false }
  flat_frame: { enabled: false }
  noise: { enabled: false }
  border_collage: { enabled: false }
  text: { enabled: false }
  near_duplicate:
    enabled: true
    max_hamming_distance: 5
hard_gate_rules:
  forbid_corner_watermarks: true
"""
        )
        img = _textured_rgb(128, 128, (110, 130, 150), 99)
        res = evaluate_batch([_make_loaded(img, "a.png"), _make_loaded(img, "b.png")], policy)
        self.assertEqual(res.results[0]["status"], "REVIEW")
        self.assertEqual(res.results[1]["status"], "REVIEW")
        self.assertNotIn("NEAR_DUPLICATE", res.results[1]["reason_codes"])

    def test_major1_dedup_o_n_large_batch_no_quadratic_scan(self) -> None:
        dedup = BatchDeduplicator(NearDuplicateGateConfig(enabled=True, max_hamming_distance=2))
        # Insert 80 well-separated 64-bit hashes (all pairwise Hamming distance >= 8)
        for i in range(80):
            # Spread bits across all 8 bytes so MIH buckets have zero collisions
            h_val = ((i * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
            sig = DedupSignature(content_hash=f"c{i}", dhash=h_val, phash=None)
            res = dedup.check_and_register_signature(i, f"img_{i}.png", sig)
            self.assertEqual(res.status, "PASS")
            if i >= 65:
                # Beyond 64 peers with empty l1_hits, avoids O(N) linear scan
                self.assertIsNone(res.metrics["min_hamming_distance"])

    def test_major3_output_files_have_0644_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            idx_path = out_dir / "dedup_idx.json"
            Image.fromarray(_textured_rgb(128, 128, (100, 120, 140), 7)).save(in_dir / "a.png")
            Image.fromarray(np.full((128, 128, 3), 128, dtype=np.uint8)).save(in_dir / "flat.png")

            policy = load_policy_text(
                f"""
name: perm_check
gates:
  resolution: {{ enabled: false }}
  blur: {{ enabled: false }}
  clipping: {{ enabled: false }}
  flat_frame: {{ enabled: true, min_luma_std: 10.0, min_dynamic_range: 20.0 }}
  noise: {{ enabled: false }}
  border_collage: {{ enabled: false }}
  near_duplicate:
    enabled: true
    index_path: "{idx_path}"
"""
            )
            run_batch_qa(in_dir, out_dir, policy, route_mode="none")
            for fpath in (out_dir / "qa_report.json", out_dir / "reroll_manifest.jsonl", idx_path):
                mode = stat.S_IMODE(os.stat(fpath).st_mode)
                self.assertEqual(mode, 0o644, f"Expected 0o644 for {fpath}, got {oct(mode)}")

    def test_major4_comfyui_rgba_alpha_and_mask_mismatch_and_model_path(self) -> None:
        node = ImagesealBatchGate()
        # 4-channel RGBA float batch with transparent background + opaque center
        rgba = np.zeros((1, 64, 64, 4), dtype=np.float32)
        rgba[0, 16:48, 16:48, :3] = 0.6
        rgba[0, 16:48, 16:48, 3] = 1.0

        rgba_policy = """
name: rgba_check
gates:
  resolution: { enabled: false }
  blur: { enabled: false }
  clipping: { enabled: false }
  flat_frame: { enabled: false }
  noise: { enabled: false }
  border_collage: { enabled: false }
  transparent_bg:
    enabled: true
    require_alpha: true
"""
        _, _, _, _, rep_json, passed_cnt, rej_cnt = node.audit_batch(
            rgba, policy_preset="custom_yaml", custom_policy_yaml=rgba_policy
        )
        self.assertEqual(passed_cnt, 1)
        self.assertEqual(rej_cnt, 0)
        self.assertNotIn("ALPHA_MISSING", rep_json)

        # Mismatched 3D mask batch (2 masks for 3 images) must raise ValueError
        imgs3 = np.zeros((3, 64, 64, 3), dtype=np.float32)
        masks2 = np.zeros((2, 64, 64), dtype=np.float32)
        with self.assertRaises(ValueError):
            node.audit_batch(imgs3, policy_preset="custom_yaml", custom_policy_yaml=rgba_policy, mask=masks2)

        # model_path with traversal must raise PolicyError
        with self.assertRaises(PolicyError):
            node.audit_batch(rgba, policy_preset="custom_yaml", custom_policy_yaml=rgba_policy, model_path="../bad.onnx")

    def test_major5_major6_text_gate_filters_min_text_conf_and_omits_fake_quality_score(self) -> None:
        img = _make_loaded(_textured_rgb(128, 128, (120, 120, 120), 3))
        low_conf_wm = OCRBox(bbox=(2.0, 2.0, 20.0, 15.0), text="shutterstock", confidence=0.05)
        tg = TextGate(TextGateConfig(enabled=True, min_text_conf=0.35), ocr_engine=lambda _: [low_conf_wm])
        res = tg.evaluate(img)
        self.assertEqual(res.status, "PASS")
        self.assertIsNone(res.score)
        self.assertEqual(res.metrics["filtered_low_conf_boxes"], 1)

        # Even if image is REJECT by blur, TextGate PASS must not inject quality_score=100.0
        outcome = DecisionEngine().decide(
            [GateResult(gate="blur", status="REJECT", reason_code="BLUR_TOO_LOW"), res]
        )
        self.assertEqual(outcome.status, "REJECT")
        self.assertIsNone(outcome.quality_score)

    def test_major10_policy_validates_rule_booleans_and_non_negative_bounds(self) -> None:
        with self.assertRaises(PolicyError):
            load_policy_text('name: p1\nhard_gate_rules:\n  forbid_corner_watermarks: "false"\n')
        with self.assertRaises(PolicyError):
            load_policy_text('name: p2\nreview_rules:\n  composition_deviation_to_review: "false"\n')
        with self.assertRaises(PolicyError):
            load_policy_text("name: p3\ngates:\n  border_collage:\n    min_inner_step: -1.0\n")
        with self.assertRaises(PolicyError):
            load_policy_text("name: p4\ngates:\n  batch_consistency:\n    min_color_outlier_dist: -0.1\n")


if __name__ == "__main__":
    unittest.main()
