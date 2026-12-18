"""TDD regression tests for Imageseal Imageseal Route-A Negentropy Refactor."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from imageseal import (
    BatchConsistencyGate,
    BatchConsistencyGateConfig,
    DecisionEngine,
    FunctionGatePlugin,
    GateResult,
    LoadedImage,
    PathSecurityError,
    PolicyError,
    build_default_registry,
    evaluate_batch,
    list_presets,
    load_policy_text,
    load_preset,
    run_batch_qa,
)
from imageseal.cli import main as cli_main
from imageseal.comfyui_node import ImagesealBatchGate
from imageseal.gates_l1 import check_border_collage, check_noise, check_sharpness_blur
from imageseal.policy import (
    BlurGateConfig,
    BorderCollageGateConfig,
    NoiseGateConfig,
)


def _clean_structured_img(w: int = 512, h: int = 512, seed: int = 7, name: str = "clean.png") -> LoadedImage:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    r = 120 + 45 * np.sin(xx / 14.0 + seed) + 25 * (((xx // 12 + yy // 12) % 2) - 0.5)
    g = 115 + 40 * np.cos((xx + yy) / 16.0) + 25 * (((xx // 12 + yy // 12) % 2) - 0.5)
    b = 125 + 35 * np.sin((xx - yy) / 18.0)
    rgb = np.clip(np.stack([r, g, b], axis=-1) + rng.normal(0, 1.0, size=(h, w, 3)), 15, 240).astype(np.uint8)
    return LoadedImage(path=Path(name), rgb=rgb, width=w, height=h, icc_converted=False, fmt="PNG")


class TestV200NegentropyRefactor(unittest.TestCase):
    def test_v200_01_blur_normalized_and_noise_decoupled(self) -> None:
        # High-noise image should NOT masquerade as ultra-sharp once Gaussian pre-filter is enabled
        rng = np.random.default_rng(42)
        noisy_rgb = np.clip(128 + rng.normal(0, 20.0, size=(1024, 1024, 3)), 0, 255).astype(np.uint8)
        noisy_img = LoadedImage(path=Path("noisy.png"), rgb=noisy_rgb, width=1024, height=1024, icc_converted=False, fmt="PNG")

        raw_res = check_sharpness_blur(
            noisy_img, BlurGateConfig(enabled=True, min_laplacian_var=15.0, normalize_size=None, denoise_before_laplacian=False)
        )
        norm_res = check_sharpness_blur(
            noisy_img, BlurGateConfig(enabled=True, min_laplacian_var=15.0, normalize_size=512, denoise_before_laplacian=True)
        )
        self.assertEqual(norm_res.metrics["normalized_to"], 512)
        self.assertLess(norm_res.metrics["laplacian_var"], raw_res.metrics["laplacian_var"] * 0.1)

    def test_v200_02_noise_catches_chroma_and_excludes_crushed_blocks(self) -> None:
        clean = _clean_structured_img(512, 512, seed=1)
        clean_res = check_noise(clean, NoiseGateConfig(enabled=True, max_noise_sigma=6.5, patch_percentile=50.0, include_chroma=True))
        self.assertEqual(clean_res.status, "PASS")

        # Pure chroma noise (constant luma ~128, noisy R-B opponent) should be caught when include_chroma=True
        rng = np.random.default_rng(99)
        delta = rng.normal(0, 18.0, size=(512, 512))
        r = np.clip(128 + delta, 0, 255)
        g = np.full((512, 512), 128.0)
        b = np.clip(128 - (0.299 / 0.114) * delta, 0, 255)
        chroma_rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
        chroma_img = LoadedImage(path=Path("chroma.png"), rgb=chroma_rgb, width=512, height=512, icc_converted=False, fmt="PNG")
        res = check_noise(chroma_img, NoiseGateConfig(enabled=True, max_noise_sigma=6.5, patch_percentile=50.0, include_chroma=True))
        self.assertEqual(res.status, "REJECT")
        self.assertEqual(res.reason_code, "EXCESSIVE_NOISE")
        self.assertGreater(res.metrics["chroma_noise_sigma"], 6.0)

    def test_v200_03_border_requires_inner_step_and_detects_wide_collage_gutter(self) -> None:
        # 1. Dark smooth gradient fading to black at edges should NOT trigger UNEXPECTED_BORDER
        yy, _xx = np.mgrid[0:512, 0:512]
        grad = np.clip((yy - 100) * 0.3, 0, 255).astype(np.uint8)
        dark_fade = np.stack([grad, grad, grad], axis=-1)
        dark_img = LoadedImage(path=Path("dark.png"), rgb=dark_fade, width=512, height=512, icc_converted=False, fmt="PNG")
        r_dark = check_border_collage(dark_img, BorderCollageGateConfig(enabled=True, max_border_pct=4.0, min_inner_step=12.0))
        self.assertEqual(r_dark.status, "PASS")

        # 2. Sharp letterbox black bars over bright scene MUST still trigger UNEXPECTED_BORDER
        framed = _clean_structured_img(512, 512, seed=2).rgb.copy()
        framed[:40, :, :] = 0
        framed[-40:, :, :] = 0
        framed_img = LoadedImage(path=Path("framed.png"), rgb=framed, width=512, height=512, icc_converted=False, fmt="PNG")
        r_framed = check_border_collage(framed_img, BorderCollageGateConfig(enabled=True, max_border_pct=4.0, min_inner_step=12.0))
        self.assertEqual(r_framed.status, "REJECT")
        self.assertEqual(r_framed.reason_code, "UNEXPECTED_BORDER")

        # 3. 16px wide solid white gutter in center of 2x1 collage MUST trigger COLLAGE_GRID
        collage = _clean_structured_img(512, 512, seed=3).rgb.copy()
        collage[:, 248:264, :] = 255
        collage_img = LoadedImage(path=Path("collage.png"), rgb=collage, width=512, height=512, icc_converted=False, fmt="PNG")
        r_col = check_border_collage(collage_img, BorderCollageGateConfig(enabled=True, check_collage_grid=True))
        self.assertEqual(r_col.status, "REJECT")
        self.assertEqual(r_col.reason_code, "COLLAGE_GRID")

    def test_v200_04_batch_consistency_distance_floor_prevents_tight_cohort_false_reject(self) -> None:
        # 5 nearly identical studio frames (tiny color drift dist << 0.15) must ALL PASS
        imgs = []
        base = _clean_structured_img(256, 256, seed=10).rgb
        for i, shift in enumerate((0, 0, 0, 1, 5)):
            rgb = np.clip(base.astype(np.int16) + shift, 0, 255).astype(np.uint8)
            imgs.append(LoadedImage(path=Path(f"s{i}.png"), rgb=rgb, width=256, height=256, icc_converted=False, fmt="PNG"))
        gate = BatchConsistencyGate(
            BatchConsistencyGateConfig(
                enabled=True,
                min_batch_size=3,
                max_color_histogram_dist=0.45,
                min_color_outlier_dist=0.15,
                outlier_z_threshold=2.5,
            )
        )
        sigs = [gate.extract_signature(im, item_id=im.path.name) for im in imgs]
        res_list = gate.evaluate_cohort(sigs)
        for r in res_list:
            self.assertEqual(r.status, "PASS", f"Unexpected reject on tight studio cohort: {r.message}")

    def test_v200_05_fail_closed_watermark_and_strict_rule_key_validation(self) -> None:
        # 1. Unknown rule key raises PolicyError instead of silently passing
        with self.assertRaises(PolicyError):
            load_policy_text("name: bad\nhard_gate_rules:\n  forbid_watermarks_typo: true\ngates: {}\n")
        with self.assertRaises(PolicyError):
            load_policy_text("name: bad\nreview_rules:\n  nonexistent_rule: true\ngates: {}\n")

        # 2. Fail-closed: forbid_corner_watermarks: true + TextGate SKIPPED(DEPENDENCY_MISSING) -> REVIEW
        pol = load_preset("social_media_content")
        engine = DecisionEngine()
        outcome = engine.decide(
            [
                GateResult(gate="resolution", status="PASS"),
                GateResult(gate="text", status="SKIPPED", reason_code="DEPENDENCY_MISSING", hard_gate=False),
            ],
            policy=pol,
        )
        self.assertEqual(outcome.status, "REVIEW")
        self.assertIn("DEPENDENCY_MISSING", outcome.reason_codes)

    def test_v200_06_symlink_parent_dir_blocked_for_ref_mask_and_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside"
            outside.mkdir()
            secret_img = outside / "ref.png"
            Image.fromarray(_clean_structured_img(512, 512).rgb).save(secret_img)
            secret_model = outside / "m.onnx"
            secret_model.write_bytes(b"fake")

            in_dir = root / "in"
            in_dir.mkdir()
            Image.fromarray(_clean_structured_img(512, 512).rgb).save(in_dir / "a.png")

            ref_dir = root / "refs"
            ref_dir.mkdir()
            os.symlink(outside, ref_dir / "link_sub")

            # Passing a file inside symlinked parent dir to --model-path must exit 1
            rc = cli_main(
                [
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "character_consistency",
                    "--out", str(root / "out1"),
                    "--model-path", str(ref_dir / "link_sub" / "m.onnx"),
                ]
            )
            self.assertEqual(rc, 1)

            # Passing a symlinked parent dir reference path to run_batch_qa must raise PathSecurityError
            with self.assertRaises(PathSecurityError):
                run_batch_qa(
                    input_path=in_dir,
                    output_dir=root / "out2",
                    policy=load_preset("t2i_batch_hygiene"),
                    reference_path=ref_dir / "link_sub" / "ref.png",
                )

    def test_v200_07_dedup_not_polluted_by_hard_gate_rule_reject_and_real_min_hamming(self) -> None:
        img_a = _clean_structured_img(512, 512, seed=11, name="a.png")
        img_b = _clean_structured_img(512, 512, seed=11, name="b.png")
        yy, xx = np.mgrid[0:512, 0:512]
        c_rgb = np.clip(np.stack([220 - 0.35 * xx + 45 * np.sin(yy / 2.3), 40 + 0.35 * yy + 45 * np.cos(xx / 2.1), 130 + 30 * np.sin((xx - yy) / 5.0)], axis=-1), 15, 240).astype(np.uint8)
        img_c = LoadedImage(path=Path("c.png"), rgb=c_rgb, width=512, height=512, icc_converted=False, fmt="PNG")

        # Custom plugin marks img_a as REVIEW(WATERMARK_DETECTED); hard_gate_rules upgrades it to REJECT
        pol = replace(
            load_preset("t2i_batch_hygiene"),
            hard_gate_rules={"forbid_corner_watermarks": True},
        )
        reg = build_default_registry()
        reg.register(
            FunctionGatePlugin(
                name="text",
                tier="L2",
                hard_gate=False,
                fn=lambda ctx: GateResult(
                    gate="text",
                    status="REVIEW" if ctx.candidate.path.name == "a.png" else "PASS",
                    reason_code="WATERMARK_DETECTED" if ctx.candidate.path.name == "a.png" else "",
                    hard_gate=False,
                ),
            ),
            replace=True,
        )
        res = evaluate_batch([img_a, img_b, img_c], pol, registry=reg)
        # img_a rejected via hard_gate_rules -> must NOT pollute dedup -> img_b (same pixels, clean) must PASS!
        self.assertEqual(res.rejected_indices, [0])
        self.assertEqual(res.passed_indices, [1, 2])
        # Real min_hamming_distance for img_c vs img_b must NOT be fake 64
        dup_gate_c = [g for g in res.results[2]["gates"] if g["gate"] == "near_duplicate"][0]
        self.assertIsNotNone(dup_gate_c["metrics"]["min_hamming_distance"])
        self.assertLess(dup_gate_c["metrics"]["min_hamming_distance"], 64)

    def test_v200_08_comfyui_mask_semantics_from_policy_preserves_custom_yaml(self) -> None:
        node = ImagesealBatchGate()
        custom_yaml = """
name: custom_edit
mask_semantics: editable_region
gates:
  resolution:
    enabled: true
    min_width: 64
    min_height: 64
  blur:
    enabled: false
  clipping:
    enabled: false
"""
        batch = np.zeros((1, 64, 64, 3), dtype=np.float32) + 0.5
        mask = np.ones((1, 64, 64), dtype=np.float32)
        _, _, _, _, _, p_cnt, r_cnt = node.audit_batch(
            batch,
            policy_preset="custom_yaml",
            custom_policy_yaml=custom_yaml,
            mask=mask,
            mask_semantics="from_policy",
        )
        self.assertEqual(p_cnt, 1)
        self.assertEqual(r_cnt, 0)

    def test_v200_09_external_vlm_judge_hook_and_all_presets_v2(self) -> None:
        # All 6 presets load cleanly and declare version 2.0
        for name in list_presets():
            p = load_preset(name)
            self.assertEqual(p.version, "2.0")

        # External VLM Judge plugin hooks cleanly into evaluate_batch
        img = _clean_structured_img(512, 512, seed=5, name="hand.png")
        reg = build_default_registry()
        reg.register(
            FunctionGatePlugin(
                name="vlm_judge",
                tier="L3",
                hard_gate=True,
                fn=lambda ctx: GateResult(
                    gate="vlm_judge",
                    status="REJECT",
                    reason_code="EXTERNAL_VLM_DEFECT",
                    hard_gate=True,
                    message=f"VLM detected 7 fingers for prompt={ctx.prompt!r}",
                ),
            )
        )
        res = evaluate_batch([img], load_preset("t2i_batch_hygiene"), prompts="hand close-up", registry=reg)
        self.assertEqual(res.rejected, 1)
        self.assertIn("EXTERNAL_VLM_DEFECT", res.results[0]["reason_codes"])


if __name__ == "__main__":
    unittest.main()
