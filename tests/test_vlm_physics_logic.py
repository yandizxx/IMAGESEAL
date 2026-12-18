"""Tests for Imageseal Imageseal Atomic Physics Logic VLM Rubric (physical_logic & text_and_physics)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from imageseal import (
    VLMTextLogicJudge,
    evaluate_batch,
    list_presets,
    load_preset,
)
from imageseal.cli import main as cli_main
from imageseal.io import LoadedImage


def _make_textured_rgb(w: int = 512, h: int = 512, seed: int = 42) -> np.ndarray:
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


def _save_png(rgb: np.ndarray, path: Path) -> Path:
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")
    return path


class TestV221PhysicsLogicVLM(unittest.TestCase):
    def test_story_physics_vlm_preset_loads_and_lists(self) -> None:
        presets = list_presets()
        self.assertIn("story_physics_vlm", presets)
        pol = load_preset("story_physics_vlm")
        self.assertTrue(pol.vlm_judge.enabled)
        self.assertFalse(pol.vlm_judge.required)
        self.assertEqual(pol.vlm_judge.check_mode, "physical_logic")
        self.assertFalse(pol.vlm_judge.strict_physics_reject)
        self.assertTrue(pol.vlm_judge.skip_if_l1_rejected)

    def test_soft_physics_reject_downgraded_to_review_by_default_and_honored_when_strict(self) -> None:
        def soft_shadow_transport(url, headers, payload, timeout_s):
            verdict = {
                "status": "REJECT",
                "reason_code": "PHYSICS_LIGHTING_SHADOW",
                "secondary_reason_codes": ["PHYSICS_PERSPECTIVE_REFLECTION"],
                "checks": {
                    "gravity_contact": "pass",
                    "anatomy_function": "pass",
                    "lighting_shadow": "fail",
                    "perspective_reflection": "warn",
                },
                "confidence": 0.78,
                "issues": ["Left bench shadow points opposite to right tree shadow"],
                "summary": "Conflicting shadow directions detected.",
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(verdict)}]}}]}

        pol = load_preset("story_physics_vlm")
        vlm_cfg = replace(
            pol.vlm_judge,
            provider="gemini",
            api_key_env="TEST_PHYS_KEY",
            strict_physics_reject=False,
        )
        pol_soft = replace(pol, vlm_judge=vlm_cfg)
        img = _make_loaded(_make_textured_rgb(seed=21), "shadow.png")

        with patch.dict(os.environ, {"TEST_PHYS_KEY": "secret-k"}, clear=False):
            res_soft = evaluate_batch([img], pol_soft, vlm_judge=VLMTextLogicJudge(vlm_cfg, transport=soft_shadow_transport))

        self.assertEqual(res_soft.reviewed, 1)
        self.assertEqual(res_soft.rejected, 0)
        self.assertEqual(res_soft.results[0]["action"], "review")
        self.assertIn("PHYSICS_LIGHTING_SHADOW", res_soft.results[0]["reason_codes"])
        self.assertIn("PHYSICS_PERSPECTIVE_REFLECTION", res_soft.results[0]["reason_codes"])
        vlm_gate = [g for g in res_soft.results[0]["gates"] if g["gate"] == "vlm_judge"][0]
        self.assertTrue(vlm_gate["metrics"].get("downgraded_from_reject"))
        self.assertEqual(vlm_gate["metrics"]["checks"]["lighting_shadow"], "fail")

        # When strict_physics_reject=True, soft lighting/perspective REJECT is preserved
        vlm_cfg_strict = replace(vlm_cfg, strict_physics_reject=True)
        pol_strict = replace(pol, vlm_judge=vlm_cfg_strict)
        with patch.dict(os.environ, {"TEST_PHYS_KEY": "secret-k"}, clear=False):
            res_strict = evaluate_batch(
                [img], pol_strict, vlm_judge=VLMTextLogicJudge(vlm_cfg_strict, transport=soft_shadow_transport)
            )
        self.assertEqual(res_strict.rejected, 1)
        self.assertTrue(res_strict.results[0]["recommend_reroll"])

    def test_mixed_hard_and_soft_defects_stay_reject_and_surface_both(self) -> None:
        seen_sys: list[str] = []

        def mixed_transport(url, headers, payload, timeout_s):
            seen_sys.append(payload["messages"][0]["content"])
            verdict = {
                "status": "REJECT",
                "reason_code": "PHYSICS_GRAVITY_CONTACT",
                "secondary_reason_codes": ["PHYSICS_LIGHTING_SHADOW", "IN_IMAGE_TEXT_LOGIC_ERROR"],
                "checks": {
                    "text_rendering": "pass",
                    "text_logic": "fail",
                    "gravity_contact": "fail",
                    "anatomy_function": "pass",
                    "lighting_shadow": "warn",
                    "perspective_reflection": "pass",
                },
                "confidence": 0.94,
                "issues": ["Coffee mug floats 5cm above table", "Menu sign says 'OPEN 25 HOURS'"],
                "summary": "Floating mug and illogical signage.",
            }
            return {"choices": [{"message": {"content": json.dumps(verdict)}}]}

        pol = load_preset("story_physics_vlm")
        vlm_cfg = replace(
            pol.vlm_judge,
            provider="openai_compat",
            api_key_env="TEST_PHYS_KEY",
            check_mode="text_and_physics",
            strict_physics_reject=False,
        )
        pol = replace(pol, vlm_judge=vlm_cfg)
        img = _make_loaded(_make_textured_rgb(seed=22), "mixed.png")

        with patch.dict(os.environ, {"TEST_PHYS_KEY": "sk-phys"}, clear=False):
            res = evaluate_batch([img], pol, vlm_judge=VLMTextLogicJudge(vlm_cfg, transport=mixed_transport))

        self.assertIn("text_rendering", seen_sys[0])
        self.assertIn("gravity_contact", seen_sys[0])
        self.assertEqual(res.rejected, 1)
        codes = res.results[0]["reason_codes"]
        self.assertIn("PHYSICS_GRAVITY_CONTACT", codes)
        self.assertIn("PHYSICS_LIGHTING_SHADOW", codes)
        self.assertIn("IN_IMAGE_TEXT_LOGIC_ERROR", codes)
        self.assertTrue(res.results[0]["recommend_reroll"])

    def test_hallucinated_reason_code_falls_back_to_mode_default_and_l1_short_circuits(self) -> None:
        calls = 0

        def bad_code_transport(url, headers, payload, timeout_s):
            nonlocal calls
            calls += 1
            verdict = {
                "status": "REJECT",
                "reason_code": "MADE_UP_PHYSICS_CODE",
                "confidence": 0.85,
                "issues": ["Hand passes through solid wooden table"],
                "summary": "Clipping error.",
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(verdict)}]}}]}

        pol = load_preset("story_physics_vlm")
        vlm_cfg = replace(pol.vlm_judge, provider="gemini", api_key_env="TEST_PHYS_KEY")
        pol = replace(pol, vlm_judge=vlm_cfg)

        flat_bad = _make_loaded(np.full((512, 512, 3), 120, dtype=np.uint8), "flat.png")
        good = _make_loaded(_make_textured_rgb(seed=23), "good.png")

        with patch.dict(os.environ, {"TEST_PHYS_KEY": "secret-k"}, clear=False):
            res = evaluate_batch(
                [flat_bad, good],
                pol,
                vlm_judge=VLMTextLogicJudge(vlm_cfg, transport=bad_code_transport),
            )

        self.assertEqual(calls, 1)
        self.assertIn("PHYSICS_GRAVITY_CONTACT", res.results[1]["reason_codes"])
        self.assertNotIn("MADE_UP_PHYSICS_CODE", res.results[1]["reason_codes"])

    def test_cli_vlm_check_mode_guard_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_dir = td_p / "in"
            out_dir = td_p / "out"
            in_dir.mkdir()
            _save_png(_make_textured_rgb(512, 512, seed=25), in_dir / "clean.png")

            # 1) --vlm-check-mode on policy with vlm_judge.enabled=false -> exit 1
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                code = cli_main([
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "t2i_batch_hygiene",
                    "--out", str(out_dir / "run1"),
                    "--vlm-check-mode", "physical_logic",
                ])
            self.assertEqual(code, 1)
            self.assertIn("vlm_judge.enabled is false", err_buf.getvalue())

            # 2) Valid override on story_physics_vlm (missing API key -> REVIEW, exit 0)
            out_buf = io.StringIO()
            err_buf2 = io.StringIO()
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GEMINI_API_KEY", None)
                with redirect_stdout(out_buf), redirect_stderr(err_buf2):
                    code2 = cli_main([
                        "audit",
                        "--input", str(in_dir),
                        "--policy", "story_physics_vlm",
                        "--out", str(out_dir / "run2"),
                        "--vlm-provider", "gemini",
                        "--vlm-check-mode", "text_and_physics",
                    ])
            self.assertEqual(code2, 0)
            payload2 = json.loads(out_buf.getvalue())
            self.assertEqual(payload2["reviewed"], 1)


if __name__ == "__main__":
    unittest.main()
