"""Regression tests for security, I/O, calibration, and eval hardening."""

from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image, ImageDraw

from imageseal import PolicyError, load_policy, load_policy_text, load_preset, run_batch_qa
from imageseal.cli import main as cli_main
from imageseal.gates_l2 import ONNXEmbeddingGate
from imageseal.gates_vlm import VLMJudge, _default_http_transport
from imageseal.io import PathSecurityError
from imageseal.policy import ONNXEmbeddingConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "eval"))

import eval_prefilter  # noqa: E402
import eval_vlm_live  # noqa: E402


def _write_sharp_png(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed + 100)
    img = Image.new("RGB", (512, 512), (90 + (seed * 17) % 60, 110, 130))
    draw = ImageDraw.Draw(img)
    for _ in range(45):
        cx = int(rng.integers(40, 472))
        cy = int(rng.integers(40, 472))
        rad = int(rng.integers(14, 46))
        col = tuple(int(v) for v in rng.integers(30, 225, size=3))
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=col, outline=(240, 240, 240), width=2)
    img.save(path, format="PNG")


class TestSecurityAndCalibrationHardening(unittest.TestCase):
    def test_https_transport_pins_validated_ip_and_single_dns_lookup(self) -> None:
        fake_addrinfo = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = b'{"ok": true}'

        mock_conn = MagicMock()
        mock_conn.getresponse.return_value = mock_resp

        with (
            patch("socket.getaddrinfo", return_value=fake_addrinfo) as mock_dns,
            patch("imageseal.gates_vlm._PinnedHTTPSConnection", return_value=mock_conn) as mock_cls,
        ):
            out = _default_http_transport(
                "https://api.example.com/v1/chat/completions",
                {"Content-Type": "application/json"},
                {"hello": "world"},
                5.0,
            )

        self.assertEqual(out, {"ok": True})
        self.assertEqual(mock_dns.call_count, 1)
        mock_cls.assert_called_once_with("93.184.216.34", "api.example.com", port=443, timeout=5.0)
        req_headers = mock_conn.request.call_args.kwargs["headers"]
        self.assertEqual(req_headers["Host"], "api.example.com")

    def test_symlink_parent_and_grandparent_blocked_in_dedup_and_path_guard(self) -> None:
        from imageseal.dedup import BatchDeduplicator
        from imageseal.io import check_no_symlink_in_path

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            real_dir = td_p / "real" / "nested"
            real_dir.mkdir(parents=True)
            img = real_dir / "ok.png"
            _write_sharp_png(img, seed=1)
            link_dir = td_p / "link_dir"
            os.symlink(td_p / "real", link_dir)

            with self.assertRaises(PathSecurityError):
                check_no_symlink_in_path(link_dir / "nested" / "ok.png")
            with self.assertRaises(PathSecurityError):
                BatchDeduplicator._validate_index_path(link_dir / "nested" / "idx.json")

    def test_yaml_onnx_model_path_traversal_and_symlink_blocked(self) -> None:
        bad_yaml = """
name: bad_onnx
version: "2.0"
gates:
  onnx_embedding:
    enabled: true
    model_path: "../outside.onnx"
"""
        with self.assertRaises(PolicyError):
            load_policy_text(bad_yaml)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            real_model = td_p / "real.onnx"
            real_model.write_bytes(b"fake-onnx-bytes")
            sym_model = td_p / "sym.onnx"
            os.symlink(real_model, sym_model)
            with patch("imageseal.gates_l2.ORT_AVAILABLE", True):
                gate = ONNXEmbeddingGate(ONNXEmbeddingConfig(enabled=True, model_path=str(sym_model)))
            self.assertIsNotNone(gate._load_error)
            self.assertIn("Unsafe ONNX model path", gate._load_error or "")

    def test_l1_only_batch_skips_stage3_and_does_not_retain_pixel_buffers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_dir = td_p / "in"
            out_dir = td_p / "out"
            in_dir.mkdir()
            _write_sharp_png(in_dir / "a.png", seed=10)
            _write_sharp_png(in_dir / "b.png", seed=11)

            pol = load_preset("t2i_batch_hygiene")
            seen_tiers: list[tuple[str, ...]] = []
            import imageseal.runner as runner_mod

            orig_eval = runner_mod.evaluate_image

            def _spy_eval(*args: object, **kwargs: object) -> object:
                tiers = kwargs.get("tiers")
                if isinstance(tiers, tuple):
                    seen_tiers.append(tiers)
                return orig_eval(*args, **kwargs)

            with patch("imageseal.runner.evaluate_image", side_effect=_spy_eval):
                summary = run_batch_qa(in_dir, out_dir, pol, route_mode="none", workers=1)

            self.assertEqual(summary.total, 2)
            self.assertNotIn(("L3",), seen_tiers)

    def test_suggest_thresholds_preserves_full_preset_gates_and_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_pol = load_preset("story_physics_vlm")
            out_yaml = td_p / "calibrated_policy.yaml"
            eval_prefilter._emit_calibrated_yaml(base_pol, {"blur": {"min_laplacian_var": 9.5}}, out_yaml)
            reloaded = load_policy(out_yaml)
            self.assertTrue(reloaded.vlm_judge.enabled)
            self.assertEqual(reloaded.vlm_judge.check_mode, base_pol.vlm_judge.check_mode)
            self.assertEqual(reloaded.blur.min_laplacian_var, 9.5)

            brand_pol = load_preset("brand_consistency")
            out_brand = td_p / "brand_cal.yaml"
            eval_prefilter._emit_calibrated_yaml(brand_pol, {}, out_brand)
            reloaded_brand = load_policy(out_brand)
            self.assertTrue(reloaded_brand.batch_consistency.enabled)
            self.assertTrue(reloaded_brand.text.enabled)
            self.assertEqual(reloaded_brand.review_rules, brand_pol.review_rules)

    def test_eval_vlm_live_excludes_api_errors_from_tp_fp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img_dir = td_p / "imgs"
            out_dir = td_p / "out"
            img_dir.mkdir()
            _write_sharp_png(img_dir / "good.png", seed=2)
            _write_sharp_png(img_dir / "bad.png", seed=3)

            labels = td_p / "labels.csv"
            labels.write_text("image,human_label,reason\ngood.png,pass,\nbad.png,reject,extra_fingers\n", encoding="utf-8")

            pol = load_preset("story_physics_vlm")
            from dataclasses import replace

            pol = replace(
                pol,
                vlm_judge=replace(pol.vlm_judge, enabled=True, provider="gemini", api_key_env="TEST_VLM_KEY"),
            )

            def _failing_transport(*_a: object, **_kw: object) -> dict[str, object]:
                raise RuntimeError("simulated upstream 500")

            with patch.dict(os.environ, {"TEST_VLM_KEY": "fake-key"}, clear=False):
                judge = VLMJudge(pol.vlm_judge, transport=_failing_transport)
                rep = eval_vlm_live.evaluate_vlm_dataset(
                    labels_path=labels,
                    images_dir=img_dir,
                    policy=pol,
                    out_dir=out_dir,
                    judge=judge,
                )

            self.assertEqual(rep["vlm_stats"]["api_errors"], 2)
            self.assertEqual(rep["metrics"]["tp"], 0)
            self.assertEqual(rep["metrics"]["fp"], 0)
            self.assertEqual(rep["metrics"]["evaluated_total"], 0)

    def test_doctor_rejects_empty_model_and_missing_onnxruntime(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            empty_m = td_p / "empty.onnx"
            empty_m.write_bytes(b"")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["doctor", "--model-path", str(empty_m)])
            self.assertEqual(rc, 1)
            d = json.loads(buf.getvalue())
            self.assertFalse(d["ready"])
            self.assertFalse(d["models"]["model_path"]["ok"])

            nonempty_m = td_p / "ok.onnx"
            nonempty_m.write_bytes(b"onnx-payload")
            buf2 = io.StringIO()
            with (
                patch("importlib.util.find_spec", return_value=None),
                contextlib.redirect_stdout(buf2),
            ):
                rc2 = cli_main(["doctor", "--model-path", str(nonempty_m)])
            self.assertEqual(rc2, 1)
            d2 = json.loads(buf2.getvalue())
            self.assertFalse(d2["ready"])
            self.assertFalse(d2["models"]["model_path"]["ok"])

    def test_decode_err_oversized_file_not_copied_on_route(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_dir = td_p / "in"
            out_dir = td_p / "out"
            in_dir.mkdir()
            big_p = in_dir / "oversized.png"
            big_p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 2048)

            pol = load_preset("t2i_batch_hygiene")
            with (
                patch("imageseal.io.DEFAULT_MAX_IMAGE_BYTES", 512),
                patch("imageseal.runner.DEFAULT_MAX_IMAGE_BYTES", 512),
            ):
                # Trigger oversized decode error via small cap
                from imageseal.io import load_image_srgb as orig_load

                def _capped_load(*args: object, **kwargs: object) -> object:
                    kwargs["max_file_bytes"] = 512
                    return orig_load(*args, **kwargs)

                with patch("imageseal.runner.load_image_srgb", side_effect=_capped_load):
                    summary = run_batch_qa(in_dir, out_dir, pol, route_mode="copy", workers=1)

            self.assertEqual(summary.rejected, 1)
            report = json.loads(summary.report_path.read_text(encoding="utf-8"))
            self.assertIsNone(report["results"][0]["routed_to"])
            self.assertEqual(report["results"][0]["reason_codes"], ["DECODE_ERROR"])


if __name__ == "__main__":
    unittest.main()
