"""Tests for opt-in L3 live VLM semantic benchmark harness (eval/eval_vlm_live.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "eval"))
import eval_vlm_live  # noqa: E402

from imageseal import VLMJudge, load_preset  # noqa: E402


def _save_scene(path: Path, seed: int) -> None:
    from PIL import ImageDraw
    yy, xx = np.mgrid[:512, :512].astype(np.float32)
    r = (60 + 130 * ((xx if seed % 2 == 0 else yy) / 512.0)).clip(30, 225)
    g = (190 - 110 * ((yy if seed % 3 == 0 else xx) / 512.0)).clip(30, 225)
    b = (80 + 110 * (1.0 - (xx + yy) / 1024.0)).clip(30, 225)
    img = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    cx = 120 + (seed * 67) % 260
    cy = 120 + (seed * 89) % 260
    draw.polygon([(cx - 80, cy + 70), (cx, cy - 90), (cx + 85, cy + 60)], fill=(45, 72, 115), outline=(230, 225, 200), width=5)
    draw.ellipse((440 - cx // 2, 70 + (seed * 31) % 150, 500 - cx // 2 + 80, 190 + (seed * 31) % 150), fill=(210, 140, 65), outline=(40, 40, 50), width=5)
    for k in range(6):
        draw.line((40 + k * 70, 420 - seed * 15, 90 + k * 65, 90 + seed * 12), fill=(230, 230, 220), width=4)
    img.save(path)


class TestVlmEvalHarness(unittest.TestCase):
    def test_per_category_precision_recall_f1_and_budget_separation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            img_dir = tmp_p / "imgs"
            img_dir.mkdir()
            files = [
                ("01_good.png", "pass", ""),
                ("02_hands.png", "reject", "hands"),
                ("03_floating.png", "reject", "floating"),
                ("04_budget_blocked.png", "reject", "lighting"),
            ]
            for idx, (fn, _, _) in enumerate(files):
                _save_scene(img_dir / fn, seed=10 + idx)

            labels = tmp_p / "labels.csv"
            labels.write_text(
                "image,human_label,reason,notes\n"
                + "\n".join(f"{fn},{lbl},{rsn}," for fn, lbl, rsn in files)
                + "\n",
                encoding="utf-8",
            )

            # Transport: 1st call PASS, 2nd call REJECT (hands), 3rd call PASS (missed floating)
            verdicts = [
                {"status": "PASS", "reason_code": None, "confidence": 0.95, "issues": [], "summary": "Clean"},
                {"status": "REJECT", "reason_code": "PHYSICS_ANATOMY_FUNCTION", "confidence": 0.92, "issues": ["Six fingers on left hand"], "summary": "Extra finger"},
                {"status": "PASS", "reason_code": None, "confidence": 0.85, "issues": [], "summary": "Looks okay"},
            ]
            call_i = {"n": 0}

            def _mock_transport(url, headers, payload, timeout_s):
                v = verdicts[call_i["n"]]
                call_i["n"] += 1
                return {
                    "candidates": [{"content": {"parts": [{"text": json.dumps(v)}]}}],
                    "usageMetadata": {"totalTokenCount": 250},
                }

            pol = load_preset("story_physics_vlm")
            from dataclasses import replace
            pol = replace(pol, vlm_judge=replace(pol.vlm_judge, provider="gemini", api_key_env="TEST_VLM_EVAL_KEY", max_vlm_calls=3))
            judge = VLMJudge(pol.vlm_judge, transport=_mock_transport)

            out_dir = tmp_p / "out"
            with patch.dict(os.environ, {"TEST_VLM_EVAL_KEY": "fake-key"}, clear=False):
                rep = eval_vlm_live.evaluate_vlm_dataset(
                    labels_path=labels,
                    images_dir=img_dir,
                    policy=pol,
                    out_dir=out_dir,
                    judge=judge,
                    max_vlm_calls=3,
                )

            self.assertEqual(call_i["n"], 3)
            self.assertEqual(rep["vlm_stats"]["calls"], 3)
            self.assertEqual(rep["vlm_stats"]["blocked_by_guardrail"], 1)
            self.assertEqual(rep["vlm_stats"]["total_tokens"], 750)
            # Evaluated rejects exclude budget-blocked sample: 1 caught (hands) / 2 evaluated rejects
            self.assertEqual(rep["by_reason"]["hands"]["caught"], 1)
            self.assertEqual(rep["by_reason"]["floating"]["caught"], 0)
            self.assertEqual(rep["by_reason"]["lighting"]["blocked_by_guardrail"], 1)
            self.assertTrue((out_dir / "vlm_eval_report.md").is_file())
            self.assertTrue((out_dir / "vlm_eval_report.json").is_file())

    def test_cli_missing_api_key_fails_closed(self) -> None:
        script = REPO_ROOT / "eval" / "eval_vlm_live.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            img_dir = tmp_p / "imgs"
            img_dir.mkdir()
            _save_scene(img_dir / "a.png", seed=1)
            labels = tmp_p / "labels.csv"
            labels.write_text("image,human_label,reason,notes\na.png,pass,,\n", encoding="utf-8")

            env = {"PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
            proc = subprocess.run(
                [
                    sys.executable, str(script),
                    "--labels", str(labels),
                    "--images-dir", str(img_dir),
                    "--policy", "story_physics_vlm",
                    "--provider", "gemini",
                    "--api-key-env", "NONEXISTENT_VLM_KEY_12345",
                    "--out", str(tmp_p / "out"),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("NONEXISTENT_VLM_KEY_12345", proc.stderr)


if __name__ == "__main__":
    unittest.main()
