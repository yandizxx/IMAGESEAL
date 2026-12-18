"""Tests for Imageseal Imageseal Literature-Backed Physical-Layer Discipline (L1 + L3)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from imageseal import (
    VLMTextLogicJudge,
    evaluate_batch,
    load_policy_text,
    load_preset,
)
from imageseal.cli import main as cli_main
from imageseal.gates_l1 import check_blockiness, check_spectral_grid
from imageseal.io import LoadedImage
from imageseal.policy import BlockinessGateConfig, SpectralGridGateConfig


def _make_smooth_natural(w: int = 256, h: int = 256, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 128.0 + 45.0 * np.sin(xx / 28.0) * np.cos(yy / 31.0) + 25.0 * np.cos((xx + yy) / 45.0)
    rgb = np.stack(
        [
            base + rng.normal(0, 1.5, (h, w)),
            base * 0.9 + 12.0 + rng.normal(0, 1.5, (h, w)),
            base * 0.8 + 24.0 + rng.normal(0, 1.5, (h, w)),
        ],
        axis=-1,
    )
    return np.clip(rgb, 15, 240).astype(np.uint8)


def _make_sharp_textured(w: int = 512, h: int = 512, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.linspace(40, 210, w, dtype=np.float32)[None, :, None]
    y_grad = np.linspace(30, 180, h, dtype=np.float32)[:, None, None]
    checker = (((np.arange(h)[:, None] // 8) + (np.arange(w)[None, :] // 8)) % 2) * 35.0
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = base[:, :, 0] * 0.5 + y_grad[:, :, 0] * 0.3 + checker
    rgb[:, :, 1] = base[:, :, 0] * 0.3 + y_grad[:, :, 0] * 0.5 + checker * 0.8
    rgb[:, :, 2] = base[:, :, 0] * 0.4 + y_grad[:, :, 0] * 0.4 + rng.normal(0, 2.0, (h, w))
    return np.clip(rgb, 15, 240).astype(np.uint8)


def _make_loaded(rgb: np.ndarray, name: str = "sample.png") -> LoadedImage:
    h, w = rgb.shape[:2]
    return LoadedImage(
        path=Path(name),
        rgb=rgb,
        alpha=None,
        width=w,
        height=h,
        icc_converted=False,
        icc_status="none",
        fmt="PNG",
    )


def _jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


class TestV230PhysicalDiscipline(unittest.TestCase):
    def test_l1_blockiness_smooth_passes_and_heavy_jpeg_rejects(self) -> None:
        cfg = BlockinessGateConfig(enabled=True, max_blockiness_ratio=1.65, min_boundary_diff=1.5)

        # 1) Smooth gradient must PASS (no divide-by-zero false positive)
        grad = np.tile(np.linspace(30, 220, 256, dtype=np.uint8)[None, :, None], (256, 1, 3))
        res_grad = check_blockiness(_make_loaded(grad, "grad.png"), cfg)
        self.assertEqual(res_grad.status, "PASS")

        # 2) Clean natural synthetic image must PASS
        clean = _make_smooth_natural(256, 256, seed=1)
        res_clean = check_blockiness(_make_loaded(clean, "clean.png"), cfg)
        self.assertEqual(res_clean.status, "PASS")

        # 3) Heavily compressed Q=8 JPEG must REJECT with EXCESSIVE_BLOCKINESS
        blocky = _jpeg_roundtrip(clean, quality=8)
        res_blocky = check_blockiness(_make_loaded(blocky, "blocky.jpg"), cfg)
        self.assertEqual(res_blocky.status, "REJECT")
        self.assertEqual(res_blocky.reason_code, "EXCESSIVE_BLOCKINESS")
        self.assertGreaterEqual(res_blocky.metrics["blockiness_ratio"], cfg.max_blockiness_ratio)

    def test_l1_spectral_grid_clean_passes_and_periodic_checkerboard_flags(self) -> None:
        cfg_review = SpectralGridGateConfig(enabled=True, max_peak_zscore=8.5, hard_reject=False, analysis_size=256)
        cfg_reject = SpectralGridGateConfig(enabled=True, max_peak_zscore=8.5, hard_reject=True, analysis_size=256)

        clean = _make_smooth_natural(256, 256, seed=3)
        res_clean = check_spectral_grid(_make_loaded(clean, "clean.png"), cfg_review)
        self.assertEqual(res_clean.status, "PASS")

        # Inject periodic off-axis 2D grid/checkerboard wave (typical upsampling artifact)
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        wave = 18.0 * np.cos(2.0 * np.pi * xx / 4.0) * np.cos(2.0 * np.pi * yy / 4.0)
        artifact = np.clip(clean.astype(np.float32) + wave[:, :, None], 0, 255).astype(np.uint8)

        res_rev = check_spectral_grid(_make_loaded(artifact, "grid.png"), cfg_review)
        self.assertEqual(res_rev.status, "REVIEW")
        self.assertEqual(res_rev.reason_code, "PERIODIC_GRID_ARTIFACT")
        self.assertFalse(res_rev.hard_gate)

        res_rej = check_spectral_grid(_make_loaded(artifact, "grid.png"), cfg_reject)
        self.assertEqual(res_rej.status, "REJECT")
        self.assertEqual(res_rej.reason_code, "PERIODIC_GRID_ARTIFACT")
        self.assertTrue(res_rej.hard_gate)

    def test_l3_picv_ungrounded_reject_downgraded_to_review(self) -> None:
        def ungrounded_transport(url, headers, payload, timeout_s):
            # VLM claims REJECT but all checks are "pass" and issues is empty
            verdict = {
                "status": "REJECT",
                "reason_code": "PHYSICS_GRAVITY_CONTACT",
                "checks": {
                    "gravity_contact": "pass",
                    "anatomy_function": "pass",
                    "lighting_shadow": "pass",
                    "perspective_reflection": "pass",
                },
                "confidence": 0.92,
                "issues": [],
                "summary": "Looks slightly off.",
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(verdict)}]}}]}

        pol = load_preset("story_physics_vlm")
        vlm_cfg = replace(pol.vlm_judge, provider="gemini", api_key_env="TEST_V230_KEY")
        pol = replace(pol, vlm_judge=vlm_cfg)
        img = _make_loaded(_make_sharp_textured(512, 512, seed=5), "ok.png")

        with patch.dict(os.environ, {"TEST_V230_KEY": "secret"}, clear=False):
            res = evaluate_batch([img], pol, vlm_judge=VLMTextLogicJudge(vlm_cfg, transport=ungrounded_transport))

        self.assertEqual(res.reviewed, 1)
        self.assertEqual(res.rejected, 0)
        vlm_gate = [g for g in res.results[0]["gates"] if g["gate"] == "vlm_judge"][0]
        self.assertTrue(vlm_gate["metrics"].get("ungrounded_reject_downgraded"))

    def test_l3_seen_but_overruled_pass_with_hard_fail_escalates_to_review(self) -> None:
        def overruled_transport(url, headers, payload, timeout_s):
            # VLM says PASS overall, but marked gravity_contact as "fail"!
            verdict = {
                "status": "PASS",
                "reason_code": None,
                "checks": {
                    "gravity_contact": "fail",
                    "anatomy_function": "pass",
                    "lighting_shadow": "pass",
                    "perspective_reflection": "pass",
                },
                "confidence": 0.88,
                "issues": ["Cup floats above desk"],
                "summary": "Mostly fine.",
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(verdict)}]}}]}

        pol = load_preset("story_physics_vlm")
        vlm_cfg = replace(pol.vlm_judge, provider="gemini", api_key_env="TEST_V230_KEY")
        pol = replace(pol, vlm_judge=vlm_cfg)
        img = _make_loaded(_make_sharp_textured(512, 512, seed=6), "conflict.png")

        with patch.dict(os.environ, {"TEST_V230_KEY": "secret"}, clear=False):
            res = evaluate_batch([img], pol, vlm_judge=VLMTextLogicJudge(vlm_cfg, transport=overruled_transport))

        self.assertEqual(res.reviewed, 1)
        self.assertEqual(res.passed, 0)
        self.assertIn("PHYSICS_GRAVITY_CONTACT", res.results[0]["reason_codes"])
        vlm_gate = [g for g in res.results[0]["gates"] if g["gate"] == "vlm_judge"][0]
        self.assertTrue(vlm_gate["metrics"].get("verdict_checks_conflict"))

    def test_l3_confidence_floor_selective_abstention(self) -> None:
        def make_transport(conf: float):
            def _fn(url, headers, payload, timeout_s):
                verdict = {
                    "status": "REJECT",
                    "reason_code": "PHYSICS_ANATOMY_FUNCTION",
                    "checks": {
                        "gravity_contact": "pass",
                        "anatomy_function": "fail",
                        "lighting_shadow": "pass",
                        "perspective_reflection": "pass",
                    },
                    "confidence": conf,
                    "issues": ["Six fingers on right hand"],
                    "summary": "Extra finger detected.",
                }
                return {"candidates": [{"content": {"parts": [{"text": json.dumps(verdict)}]}}]}

            return _fn

        pol = load_preset("story_physics_vlm")
        vlm_cfg = replace(pol.vlm_judge, provider="gemini", api_key_env="TEST_V230_KEY", min_reject_confidence=0.75)
        pol = replace(pol, vlm_judge=vlm_cfg)
        img = _make_loaded(_make_sharp_textured(512, 512, seed=8), "hand.png")

        with patch.dict(os.environ, {"TEST_V230_KEY": "secret"}, clear=False):
            res_low = evaluate_batch([img], pol, vlm_judge=VLMTextLogicJudge(vlm_cfg, transport=make_transport(0.60)))
            res_high = evaluate_batch([img], pol, vlm_judge=VLMTextLogicJudge(vlm_cfg, transport=make_transport(0.90)))

        self.assertEqual(res_low.reviewed, 1)
        self.assertEqual(res_low.rejected, 0)
        vlm_low = [g for g in res_low.results[0]["gates"] if g["gate"] == "vlm_judge"][0]
        self.assertTrue(vlm_low["metrics"].get("low_confidence_downgraded"))

        self.assertEqual(res_high.rejected, 1)
        self.assertTrue(res_high.results[0]["recommend_reroll"])

    def test_physics_profile_directive_and_cli_guard(self) -> None:
        seen_prompts: list[str] = []

        def capture_transport(url, headers, payload, timeout_s):
            seen_prompts.append(payload["system_instruction"]["parts"][0]["text"])
            verdict = {"status": "PASS", "reason_code": None, "confidence": 0.95, "issues": [], "summary": "OK"}
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(verdict)}]}}]}

        pol = load_policy_text(
            """
name: phys_profile_test
gates:
  resolution:
    enabled: false
  blur:
    enabled: false
  clipping:
    enabled: false
  vlm_judge:
    enabled: true
    provider: gemini
    api_key_env: TEST_V230_KEY
    check_mode: physical_logic
    physics_profile: stylized
"""
        )
        img = _make_loaded(_make_smooth_natural(256, 256, seed=9), "anime.png")
        with patch.dict(os.environ, {"TEST_V230_KEY": "secret"}, clear=False):
            evaluate_batch([img], pol, vlm_judge=VLMTextLogicJudge(pol.vlm_judge, transport=capture_transport))
        self.assertIn("Domain profile=stylized", seen_prompts[0])

        # CLI guard: --vlm-physics-profile on disabled policy -> exit 1
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            in_dir.mkdir()
            Image.fromarray(_make_smooth_natural(512, 512, seed=10), mode="RGB").save(in_dir / "a.png")
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = cli_main([
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "t2i_batch_hygiene",
                    "--out", str(Path(td) / "out"),
                    "--vlm-physics-profile", "product",
                ])
            self.assertEqual(rc, 1)
            self.assertIn("vlm_judge.enabled is false", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
