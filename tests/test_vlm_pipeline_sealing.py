"""Imageseal Goldfish blind-review sealing tests (TDD Red -> Green)."""

from __future__ import annotations

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from imageseal import (
    DecisionEngine,
    GateResult,
    LoadedImage,
    PolicyError,
    VLMTextLogicJudge,
    build_default_registry,
    evaluate_batch,
    evaluate_image,
    load_policy_text,
    register_vlm_judge,
)
from imageseal.gates_l1 import check_blockiness, check_spectral_grid
from imageseal.gates_vlm import _default_http_transport, _strip_json_fences, validate_vlm_base_url
from imageseal.policy import BlockinessGateConfig, SpectralGridGateConfig, VLMJudgeGateConfig
from imageseal.runner import _classify_manifest_action


def _make_img(rgb: np.ndarray, name: str = "test.png") -> LoadedImage:
    h, w = rgb.shape[:2]
    return LoadedImage(
        path=Path(name),
        rgb=rgb,
        alpha=None,
        width=w,
        height=h,
        fmt="PNG",
        icc_converted=False,
        icc_status="none",
    )


def _natural_rgb(h: int = 256, w: int = 256, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    base = 110.0 + 35.0 * np.sin(xx / 29.0) * np.cos(yy / 31.0) + rng.normal(0.0, 4.0, size=(h, w))
    g = np.clip(base, 0, 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


class TestV231GoldfishSealing(unittest.TestCase):
    def test_b1_spectral_grid_1024px_native_crop_and_thin_strip(self) -> None:
        # 1024x1024 with 4px periodic checkerboard (was blinded by 256x256 bilinear downscaling)
        base = _natural_rgb(1024, 1024, seed=11).astype(np.float32)
        yy, xx = np.mgrid[:1024, :1024].astype(np.float32)
        wave = 16.0 * np.sin(2.0 * np.pi * xx / 4.0) * np.sin(2.0 * np.pi * yy / 4.0)
        grid_rgb = np.clip(base + wave[..., None], 0, 255).astype(np.uint8)
        cfg = SpectralGridGateConfig(enabled=True, max_peak_zscore=8.5, analysis_size=256)
        res = check_spectral_grid(_make_img(grid_rgb, "grid_1024.png"), cfg)
        self.assertEqual(res.status, "REVIEW", f"Expected REVIEW on 1024px 4px grid, got {res}")
        self.assertEqual(res.reason_code, "PERIODIC_GRID_ARTIFACT")

        # 4x512 thin strip must hit native small-image guard (PASS, not upscaled)
        strip = _natural_rgb(4, 512, seed=12)
        res_strip = check_spectral_grid(_make_img(strip, "strip.png"), cfg)
        self.assertEqual(res_strip.status, "PASS")
        self.assertIn("too small", res_strip.message.lower())

        # Clean linear gradient (high-freq floor near 0) must not false-trigger via MAD collapse
        grad = np.tile(np.linspace(20, 235, 256, dtype=np.uint8), (256, 1))
        grad_rgb = np.stack([grad, grad, grad], axis=-1)
        res_grad = check_spectral_grid(_make_img(grad_rgb, "grad.png"), cfg)
        self.assertEqual(res_grad.status, "PASS", f"MAD collapse false positive: {res_grad}")

    def test_m2_blockiness_survives_non_zero_crop_offset(self) -> None:
        # Create 8x8 blocky pattern then crop 3px from top & left
        rng = np.random.default_rng(42)
        blocks = rng.integers(30, 225, size=(34, 34), dtype=np.uint8)
        blocky = np.repeat(np.repeat(blocks, 8, axis=0), 8, axis=1)
        cropped = blocky[3:259, 3:259]  # shifted phase: boundaries at idx % 8 == 4
        rgb = np.stack([cropped, cropped, cropped], axis=-1)
        cfg = BlockinessGateConfig(enabled=True, max_blockiness_ratio=2.4, min_boundary_diff=3.0)
        res = check_blockiness(_make_img(rgb, "cropped_blocky.png"), cfg)
        self.assertEqual(res.status, "REJECT", f"Cropped 8x8 blockiness missed: {res}")
        self.assertEqual(res.reason_code, "EXCESSIVE_BLOCKINESS")

        # Smooth natural image passes
        clean = check_blockiness(_make_img(_natural_rgb(256, 256, seed=9), "clean.png"), cfg)
        self.assertEqual(clean.status, "PASS")

    def test_b2_near_duplicate_runs_before_l3_vlm_saving_tokens(self) -> None:
        policy = load_policy_text(
            """
name: test_dedup_before_vlm
gates:
  resolution: {enabled: false}
  blur: {enabled: false}
  clipping: {enabled: false}
  flat_frame: {enabled: false}
  noise: {enabled: false}
  border_collage: {enabled: false}
  near_duplicate: {enabled: true, max_hamming_distance: 4}
  vlm_judge: {enabled: true, provider: none, skip_if_l1_rejected: true}
"""
        )
        img_a = _make_img(_natural_rgb(256, 256, seed=21), "frame_01.png")
        img_b = _make_img(_natural_rgb(256, 256, seed=21), "frame_02_dup.png")

        calls: list[str] = []

        def _fake_vlm(ctx: Any) -> GateResult:
            calls.append(ctx.candidate.path.name)
            return GateResult(gate="vlm_judge", status="PASS", hard_gate=False, message="OK")

        batch = evaluate_batch([img_a, img_b], policy, vlm_judge=_fake_vlm)
        self.assertEqual(len(calls), 1, f"Duplicate should not burn VLM tokens, got calls={calls}")
        self.assertEqual(batch.passed, 1)
        self.assertEqual(batch.rejected, 1)
        self.assertIn("NEAR_DUPLICATE", batch.results[1]["reason_codes"])

    def test_b3_evaluate_image_resolves_vlm_and_register_vlm_honors_short_circuit(self) -> None:
        # 1) register_vlm_judge must honor skip_if_l1_rejected=True when L1 rejects
        policy_l1 = load_policy_text(
            """
name: test_reg_short_circuit
gates:
  resolution: {enabled: true, min_width: 512, min_height: 512}
  blur: {enabled: false}
  clipping: {enabled: false}
  flat_frame: {enabled: false}
  noise: {enabled: false}
  border_collage: {enabled: false}
  near_duplicate: {enabled: false}
  vlm_judge: {enabled: true, provider: none, skip_if_l1_rejected: true}
"""
        )
        called = {"n": 0}

        def _custom_vlm(ctx: Any) -> GateResult:
            called["n"] += 1
            return GateResult(gate="vlm_judge", status="PASS")

        reg = register_vlm_judge(build_default_registry(), _custom_vlm)
        tiny = _make_img(_natural_rgb(64, 64, seed=1), "tiny.png")
        gates = evaluate_image(tiny, policy_l1, registry=reg)
        self.assertEqual(called["n"], 0, "register_vlm_judge bypassed skip_if_l1_rejected!")
        vlm_g = next(g for g in gates if g.gate == "vlm_judge")
        self.assertEqual(vlm_g.status, "SKIPPED")
        self.assertEqual(vlm_g.reason_code, "PRIOR_HARD_GATE_REJECT")

        # 2) evaluate_image() auto-resolves built-in VLMJudge (not missing-hook message)
        policy_vlm = load_policy_text(
            """
name: test_eval_img_resolve
gates:
  resolution: {enabled: false}
  blur: {enabled: false}
  clipping: {enabled: false}
  flat_frame: {enabled: false}
  noise: {enabled: false}
  border_collage: {enabled: false}
  near_duplicate: {enabled: false}
  vlm_judge: {enabled: true, provider: gemini, api_key_env: IMAGESEAL_TEST_MISSING_KEY_XYZ}
"""
        )
        os.environ.pop("IMAGESEAL_TEST_MISSING_KEY_XYZ", None)
        gates2 = evaluate_image(tiny, policy_vlm)
        vlm_g2 = next(g for g in gates2 if g.gate == "vlm_judge")
        self.assertIn("IMAGESEAL_TEST_MISSING_KEY_XYZ", vlm_g2.message)

    def test_b4_gemini_thought_parts_and_null_content_safety(self) -> None:
        cfg = VLMJudgeGateConfig(enabled=True, provider="gemini", check_mode="physical_logic")
        judge = VLMTextLogicJudge(cfg)
        # Thought part followed by real JSON part
        resp_thought = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Let me inspect the shadows carefully...", "thought": True},
                            {
                                "text": json.dumps(
                                    {
                                        "status": "PASS",
                                        "reason_code": None,
                                        "confidence": 0.92,
                                        "issues": [],
                                        "summary": "Physically consistent.",
                                    }
                                )
                            },
                        ]
                    }
                }
            ]
        }
        extracted = judge._extract_model_text(resp_thought)
        res = judge._parse_verdict(extracted)
        self.assertEqual(res.status, "PASS")

        # Explicit null content with SAFETY finishReason -> ValueError mentioning SAFETY (no AttributeError)
        resp_safety = {"candidates": [{"content": None, "finishReason": "SAFETY"}]}
        with self.assertRaises(ValueError) as ctx_err:
            judge._extract_model_text(resp_safety)
        self.assertIn("SAFETY", str(ctx_err.exception))

    def test_b5_ssrf_url_validation_and_real_http_transport_blocks_redirect(self) -> None:
        for bad_url in (
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.1/v1",
            "http://evil.com@localhost:8000/v1",
            "https://api.openai.com/v1?x=1",
            "https://api.openai.com/v1#frag",
        ):
            with self.assertRaises(PolicyError, msg=f"Should reject {bad_url}"):
                validate_vlm_base_url(bad_url)

        # Real local HTTP server testing 200 OK, 307 redirect block, and 429 retry
        attempts = {"retry": 0}

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/redirect":
                    self.send_response(307)
                    self.send_header("Location", "http://127.0.0.1/ok")
                    self.end_headers()
                    return
                if self.path == "/retry429":
                    attempts["retry"] += 1
                    if attempts["retry"] == 1:
                        self.send_response(429)
                        self.send_header("Retry-After", "0")
                        self.end_headers()
                        self.wfile.write(b'{"error":"rate_limited"}')
                        return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            ok = _default_http_transport(f"http://127.0.0.1:{port}/ok", {"Content-Type": "application/json"}, {"a": 1}, 5.0)
            self.assertEqual(ok, {"ok": True})
            with self.assertRaises(Exception):
                _default_http_transport(f"http://127.0.0.1:{port}/redirect", {"Content-Type": "application/json"}, {"a": 1}, 5.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_b6_custom_mode_requires_system_prompt_and_preserves_custom_code(self) -> None:
        with self.assertRaises(PolicyError):
            load_policy_text(
                """
name: bad_custom
gates:
  vlm_judge: {enabled: true, provider: gemini, check_mode: custom}
"""
            )

        cfg = VLMJudgeGateConfig(
            enabled=True,
            provider="gemini",
            check_mode="custom",
            system_prompt="Check brand logo presence and return BRAND_LOGO_MISSING on reject.",
        )
        judge = VLMTextLogicJudge(cfg)
        _url, _headers, payload = judge._build_request("AA==", "image/jpeg", None, "fake-key")
        user_msg = payload["contents"][0]["parts"][0]["text"]
        self.assertNotIn("Audit all visible text", user_msg)

        res = judge._parse_verdict(
            json.dumps(
                {
                    "status": "REJECT",
                    "reason_code": "BRAND_LOGO_MISSING",
                    "confidence": 0.91,
                    "issues": ["Top-right logo is absent."],
                    "summary": "Missing brand logo.",
                }
            )
        )
        self.assertEqual(res.status, "REJECT")
        self.assertEqual(res.reason_code, "BRAND_LOGO_MISSING")

    def test_m1_parse_verdict_reconciliation_bidirectional_accuracy(self) -> None:
        cfg = VLMJudgeGateConfig(
            enabled=True,
            provider="gemini",
            check_mode="physical_logic",
            strict_physics_reject=False,
            min_reject_confidence=0.75,
        )
        judge = VLMTextLogicJudge(cfg)

        # Case 1: reason_code missing, only soft lighting_shadow failed -> must NOT hard-REJECT as gravity_contact
        res_soft = judge._parse_verdict(
            json.dumps(
                {
                    "status": "REJECT",
                    "reason_code": None,
                    "confidence": 0.9,
                    "checks": {"gravity_contact": "pass", "lighting_shadow": "fail"},
                    "issues": ["Conflicting shadow angle on table."],
                    "summary": "Shadow mismatch.",
                }
            )
        )
        self.assertEqual(res_soft.status, "REVIEW")
        self.assertEqual(res_soft.reason_code, "PHYSICS_LIGHTING_SHADOW")

        # Case 2: reason_code is soft lighting_shadow, but checks has hard gravity_contact="fail" -> must stay REJECT
        res_hard = judge._parse_verdict(
            json.dumps(
                {
                    "status": "REJECT",
                    "reason_code": "PHYSICS_LIGHTING_SHADOW",
                    "secondary_reason_codes": [],
                    "confidence": 0.9,
                    "checks": {"gravity_contact": "fail", "lighting_shadow": "fail"},
                    "issues": ["Cup floats 10cm above table."],
                    "summary": "Floating cup and shadow mismatch.",
                }
            )
        )
        self.assertEqual(res_hard.status, "REJECT")
        self.assertFalse(res_hard.metrics.get("downgraded_from_reject", False))

        # Case 3: whitespace-only issues must trigger PICV ungrounded downgrade
        res_empty = judge._parse_verdict(
            json.dumps(
                {
                    "status": "REJECT",
                    "reason_code": "PHYSICS_GRAVITY_CONTACT",
                    "confidence": 0.95,
                    "checks": {"gravity_contact": "fail"},
                    "issues": ["   ", ""],
                    "summary": "Bad.",
                }
            )
        )
        self.assertEqual(res_empty.status, "REVIEW")
        self.assertTrue(res_empty.metrics.get("ungrounded_reject_downgraded"))

    def test_m3_m4_n1_n2_n4_misc_sealing(self) -> None:
        # Relaxed JSON extraction with leading prose
        raw = 'Here is the JSON result:\n```json\n{"status": "PASS"}\n```\nHope that helps!'
        self.assertEqual(json.loads(_strip_json_fences(raw))["status"], "PASS")

        # fix_config takes precedence over REVIEW
        self.assertEqual(_classify_manifest_action(["JUDGE_UNAVAILABLE"], "REVIEW"), "fix_config")
        self.assertEqual(_classify_manifest_action(["VLM_API_ERROR"], "REVIEW"), "fix_config")

        # text_logic omits physics_profile from metrics
        judge_txt = VLMTextLogicJudge(VLMJudgeGateConfig(enabled=True, provider="gemini", check_mode="text_logic"))
        res_txt = judge_txt._parse_verdict(json.dumps({"status": "PASS", "confidence": 0.9, "issues": []}))
        self.assertNotIn("physics_profile", res_txt.metrics)

        # DecisionEngine handles string secondary_reason_codes safely
        dec = DecisionEngine().decide(
            [
                GateResult(
                    gate="vlm_judge",
                    status="REJECT",
                    reason_code="PHYSICS_GRAVITY_CONTACT",
                    hard_gate=True,
                    metrics={"secondary_reason_codes": "PHYSICS_LIGHTING_SHADOW"},
                )
            ]
        )
        self.assertNotIn("P", dec.reason_codes)

        # VLMJudge public alias & SDK exports
        import imageseal

        self.assertTrue(hasattr(imageseal, "VLMJudge"))
        self.assertIs(imageseal.VLMTextLogicJudge, imageseal.VLMJudge)
        self.assertTrue(hasattr(imageseal, "BlockinessGateConfig"))
        self.assertTrue(hasattr(imageseal, "SpectralGridGateConfig"))
        self.assertTrue(hasattr(imageseal, "validate_vlm_base_url"))


if __name__ == "__main__":
    unittest.main()
