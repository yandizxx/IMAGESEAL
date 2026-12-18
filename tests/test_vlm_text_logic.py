"""Tests for Imageseal Imageseal optional L3 VLM In-Image Text Logic Judge."""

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
    load_policy_text,
    load_preset,
    run_batch_qa,
)
from imageseal.cli import main as cli_main
from imageseal.io import LoadedImage
from imageseal.policy import PolicyError, VLMJudgeGateConfig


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


class TestV220VLMTextLogic(unittest.TestCase):
    def test_preset_loads_and_lists(self) -> None:
        presets = list_presets()
        self.assertIn("story_text_logic_vlm", presets)
        self.assertIn("vlm_judge", presets["story_text_logic_vlm"]["enabled_gates"])
        pol = load_preset("story_text_logic_vlm")
        self.assertTrue(pol.vlm_judge.enabled)
        self.assertFalse(pol.vlm_judge.required)
        self.assertEqual(pol.vlm_judge.provider, "none")
        self.assertEqual(pol.vlm_judge.check_mode, "text_logic")
        self.assertTrue(pol.vlm_judge.skip_if_l1_rejected)

    def test_base_url_ssrf_blocked_in_policy_and_local_allowed(self) -> None:
        for bad_url in ("file:///etc/passwd", "http://169.254.169.254/latest", "http://evil.example.com/v1", "ftp://example.com"):
            yaml_txt = f"""
name: bad_vlm
gates:
  vlm_judge:
    enabled: true
    provider: openai_compat
    base_url: "{bad_url}"
"""
            with self.assertRaises(PolicyError):
                load_policy_text(yaml_txt)

        for good_url in ("https://api.openai.com/v1", "http://localhost:11434/v1", "http://127.0.0.1:8000/v1"):
            yaml_txt = f"""
name: good_vlm
gates:
  vlm_judge:
    enabled: true
    provider: openai_compat
    base_url: "{good_url}"
"""
            pol = load_policy_text(yaml_txt)
            self.assertEqual(pol.vlm_judge.base_url, good_url)

    def test_gemini_transport_pass_reject_and_prompt_forwarding(self) -> None:
        calls: list[tuple[str, dict[str, str], dict[str, object], float]] = []

        def fake_gemini_transport(url, headers, payload, timeout_s):
            calls.append((url, headers, payload, timeout_s))
            if len(calls) == 1:
                verdict = {
                    "status": "PASS",
                    "reason_code": None,
                    "confidence": 0.96,
                    "issues": [],
                    "summary": "All storefront signage is sharp and logically consistent.",
                }
                text = f"```json\n{json.dumps(verdict)}\n```"
            else:
                verdict = {
                    "status": "REJECT",
                    "reason_code": "IN_IMAGE_TEXT_LOGIC_ERROR",
                    "confidence": 0.93,
                    "issues": ["Whiteboard says '2026-02-30' (invalid calendar date)"],
                    "summary": "Whiteboard date is logically impossible.",
                }
                text = json.dumps(verdict)
            return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

        pol = load_preset("story_text_logic_vlm")
        vlm_cfg = replace(
            pol.vlm_judge,
            enabled=True,
            provider="gemini",
            model="gemini-2.5-flash",
            api_key_env="TEST_GEMINI_KEY",
        )
        pol = replace(pol, vlm_judge=vlm_cfg)
        judge = VLMTextLogicJudge(vlm_cfg, transport=fake_gemini_transport)

        img1 = _make_loaded(_make_textured_rgb(seed=1), "ok.png")
        img2 = _make_loaded((255 - _make_textured_rgb(seed=2)).astype(np.uint8), "bad_logic.png")

        with patch.dict(os.environ, {"TEST_GEMINI_KEY": "secret-gemini-123"}, clear=False):
            res = evaluate_batch(
                [img1, img2],
                pol,
                prompts=["Cafe exterior with OPEN sign", "Classroom whiteboard showing February schedule"],
                vlm_judge=judge,
            )

        self.assertEqual(len(calls), 2)
        self.assertIn("models/gemini-2.5-flash:generateContent", calls[0][0])
        self.assertEqual(calls[0][1]["x-goog-api-key"], "secret-gemini-123")
        # Verify scene context prompt was forwarded into Gemini payload
        parts0 = calls[0][2]["contents"][0]["parts"]
        self.assertTrue(any("Cafe exterior with OPEN sign" in p.get("text", "") for p in parts0))

        self.assertEqual(res.passed, 1)
        self.assertEqual(res.rejected, 1)
        self.assertEqual(res.results[0]["status"], "PASS")
        self.assertEqual(res.results[1]["status"], "REJECT")
        self.assertIn("IN_IMAGE_TEXT_LOGIC_ERROR", res.results[1]["reason_codes"])
        self.assertTrue(res.results[1]["recommend_reroll"])
        self.assertEqual(res.results[1]["action"], "reroll")

    def test_openai_compat_transport_garbled_reject(self) -> None:
        seen_headers: list[dict[str, str]] = []

        def fake_openai_transport(url, headers, payload, timeout_s):
            seen_headers.append(headers)
            self.assertTrue(url.endswith("/chat/completions"))
            self.assertEqual(payload["model"], "gpt-4o-mini")
            verdict = {
                "status": "REJECT",
                "reason_code": "IN_IMAGE_TEXT_GARBLED",
                "confidence": 0.91,
                "issues": ["Book spine has melted unreadable pseudo-Latin glyphs"],
                "summary": "Garbled AI text detected on book spine.",
            }
            return {"choices": [{"message": {"content": json.dumps(verdict)}}]}

        pol = load_preset("story_text_logic_vlm")
        vlm_cfg = replace(
            pol.vlm_judge,
            enabled=True,
            provider="openai_compat",
            model="gpt-4o-mini",
            api_key_env="TEST_OPENAI_KEY",
            max_image_px=256,
        )
        pol = replace(pol, vlm_judge=vlm_cfg)
        judge = VLMTextLogicJudge(vlm_cfg, transport=fake_openai_transport)
        img = _make_loaded(_make_textured_rgb(640, 640, seed=7), "garbled.png")

        with patch.dict(os.environ, {"TEST_OPENAI_KEY": "sk-test-xyz"}, clear=False):
            res = evaluate_batch([img], pol, vlm_judge=judge)

        self.assertEqual(seen_headers[0]["Authorization"], "Bearer sk-test-xyz")
        self.assertEqual(res.rejected, 1)
        self.assertIn("IN_IMAGE_TEXT_GARBLED", res.results[0]["reason_codes"])
        self.assertTrue(res.results[0]["recommend_reroll"])

    def test_prefilter_short_circuit_skips_vlm_on_l1_reject(self) -> None:
        call_count = 0

        def counting_transport(url, headers, payload, timeout_s):
            nonlocal call_count
            call_count += 1
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "status": "PASS",
                                            "reason_code": None,
                                            "confidence": 0.99,
                                            "issues": [],
                                            "summary": "OK",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            }

        pol = load_preset("story_text_logic_vlm")
        vlm_cfg = replace(
            pol.vlm_judge,
            enabled=True,
            provider="gemini",
            api_key_env="TEST_GEMINI_KEY",
            skip_if_l1_rejected=True,
        )
        pol = replace(pol, vlm_judge=vlm_cfg)
        judge = VLMTextLogicJudge(vlm_cfg, transport=counting_transport)

        flat_bad = _make_loaded(np.full((512, 512, 3), 128, dtype=np.uint8), "flat_bad.png")
        good = _make_loaded(_make_textured_rgb(512, 512, seed=9), "good.png")

        with patch.dict(os.environ, {"TEST_GEMINI_KEY": "secret-k"}, clear=False):
            res = evaluate_batch([flat_bad, good], pol, vlm_judge=judge)

        # VLM must only be called for `good`, NOT for `flat_bad`!
        self.assertEqual(call_count, 1)
        self.assertEqual(res.rejected, 1)
        self.assertEqual(res.passed, 1)
        vlm_gate_bad = [g for g in res.results[0]["gates"] if g["gate"] == "vlm_judge"][0]
        self.assertEqual(vlm_gate_bad["status"], "SKIPPED")
        self.assertEqual(vlm_gate_bad["reason_code"], "PRIOR_HARD_GATE_REJECT")

        # When skip_if_l1_rejected=False, VLM runs even on L1-rejected images
        call_count = 0
        pol_no_skip = replace(pol, vlm_judge=replace(vlm_cfg, skip_if_l1_rejected=False))
        judge_no_skip = VLMTextLogicJudge(pol_no_skip.vlm_judge, transport=counting_transport)
        with patch.dict(os.environ, {"TEST_GEMINI_KEY": "secret-k"}, clear=False):
            evaluate_batch([flat_bad], pol_no_skip, vlm_judge=judge_no_skip)
        self.assertEqual(call_count, 1)

    def test_missing_api_key_and_api_error_fail_closed_without_secret_leak(self) -> None:
        secret = "SUPER_SECRET_API_KEY_DO_NOT_LEAK_999"
        pol = load_preset("story_text_logic_vlm")
        vlm_cfg = replace(
            pol.vlm_judge,
            enabled=True,
            required=True,
            provider="openai_compat",
            api_key_env="TEST_MISSING_OR_ERR_KEY",
        )
        pol = replace(pol, vlm_judge=vlm_cfg)
        good = _make_loaded(_make_textured_rgb(512, 512, seed=11), "good.png")

        # 1) Missing API key -> JUDGE_UNAVAILABLE (REJECT because required=True, action=fix_config)
        err_buf = io.StringIO()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEST_MISSING_OR_ERR_KEY", None)
            with redirect_stderr(err_buf):
                res_missing = evaluate_batch([good], pol)
        self.assertEqual(res_missing.rejected, 1)
        self.assertIn("JUDGE_UNAVAILABLE", res_missing.results[0]["reason_codes"])
        self.assertFalse(res_missing.results[0]["recommend_reroll"])
        self.assertEqual(res_missing.results[0]["action"], "fix_config")

        # 2) Transport error containing secret -> VLM_API_ERROR + zero secret leak in report/manifest/stderr
        def failing_transport(url, headers, payload, timeout_s):
            raise RuntimeError(f"Upstream failed for key={secret}")

        judge = VLMTextLogicJudge(vlm_cfg, transport=failing_transport)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_dir = td_p / "in"
            out_dir = td_p / "out"
            in_dir.mkdir()
            _save_png(_make_textured_rgb(512, 512, seed=12), in_dir / "img.png")

            err_buf2 = io.StringIO()
            with patch.dict(os.environ, {"TEST_MISSING_OR_ERR_KEY": secret}, clear=False):
                with redirect_stderr(err_buf2):
                    summary = run_batch_qa(in_dir, out_dir, pol, vlm_judge=judge)

            self.assertEqual(summary.rejected, 1)
            self.assertIn("VLM_API_ERROR", summary.results[0]["reason_codes"])
            self.assertFalse(summary.results[0]["recommend_reroll"])
            report_text = summary.report_path.read_text(encoding="utf-8")
            manifest_text = summary.manifest_path.read_text(encoding="utf-8")
            self.assertNotIn(secret, report_text)
            self.assertNotIn(secret, manifest_text)
            self.assertNotIn(secret, err_buf2.getvalue())
            self.assertIn('"action": "fix_config"', manifest_text)

    def test_malformed_json_from_vlm_fails_closed(self) -> None:
        def bad_json_transport(url, headers, payload, timeout_s):
            return {"choices": [{"message": {"content": "Sorry, I cannot return JSON right now."}}]}

        vlm_cfg = VLMJudgeGateConfig(
            enabled=True,
            required=False,
            provider="openai_compat",
            api_key_env="TEST_OPENAI_KEY",
        )
        pol = replace(load_preset("story_text_logic_vlm"), vlm_judge=vlm_cfg)
        judge = VLMTextLogicJudge(vlm_cfg, transport=bad_json_transport)
        good = _make_loaded(_make_textured_rgb(512, 512, seed=13), "good.png")

        with patch.dict(os.environ, {"TEST_OPENAI_KEY": "sk-test"}, clear=False):
            res = evaluate_batch([good], pol, vlm_judge=judge)
        self.assertEqual(res.reviewed, 1)
        self.assertIn("VLM_API_ERROR", res.results[0]["reason_codes"])

    def test_cli_vlm_flags_guards_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_dir = td_p / "in"
            out_dir = td_p / "out"
            in_dir.mkdir()
            _save_png(_make_textured_rgb(512, 512, seed=15), in_dir / "clean.png")

            # 1) --vlm-provider on policy with vlm_judge.enabled=false -> exit 1
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                code = cli_main([
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "t2i_batch_hygiene",
                    "--out", str(out_dir / "run1"),
                    "--vlm-provider", "gemini",
                ])
            self.assertEqual(code, 1)
            self.assertIn("vlm_judge.enabled is false", err_buf.getvalue())

            # 2) --vlm-base-url file:// -> exit 1
            err_buf2 = io.StringIO()
            with redirect_stderr(err_buf2):
                code2 = cli_main([
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "story_text_logic_vlm",
                    "--out", str(out_dir / "run2"),
                    "--vlm-provider", "openai_compat",
                    "--vlm-base-url", "file:///etc/passwd",
                ])
            self.assertEqual(code2, 1)
            self.assertIn("https://", err_buf2.getvalue())

            # 3) Missing API key with story_text_logic_vlm (required=false) -> REVIEW, exit 0 (or 2 with --fail-on-review),
            #    and --prompt does NOT trigger the old "CLI deterministic L1/L2 gates do not evaluate text prompts" warning.
            out_buf = io.StringIO()
            err_buf3 = io.StringIO()
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GEMINI_API_KEY", None)
                with redirect_stdout(out_buf), redirect_stderr(err_buf3):
                    code3 = cli_main([
                        "audit",
                        "--input", str(in_dir),
                        "--policy", "story_text_logic_vlm",
                        "--out", str(out_dir / "run3"),
                        "--vlm-provider", "gemini",
                        "--prompt", "Storefront OPEN sign",
                    ])
            self.assertEqual(code3, 0)
            self.assertNotIn("CLI deterministic L1/L2 gates do not evaluate text prompts", err_buf3.getvalue())
            payload3 = json.loads(out_buf.getvalue())
            self.assertEqual(payload3["reviewed"], 1)

            out_buf4 = io.StringIO()
            err_buf4 = io.StringIO()
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GEMINI_API_KEY", None)
                with redirect_stdout(out_buf4), redirect_stderr(err_buf4):
                    code4 = cli_main([
                        "audit",
                        "--input", str(in_dir),
                        "--policy", "story_text_logic_vlm",
                        "--out", str(out_dir / "run4"),
                        "--vlm-provider", "gemini",
                        "--fail-on-review",
                    ])
            self.assertEqual(code4, 2)


if __name__ == "__main__":
    unittest.main()
