"""Regression tests for concurrency, OOM, symlink, SSRF, and config hardening."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from imageseal.comfyui_node import ImagesealBatchGate
from imageseal.gates_face import FaceIdentityGate
from imageseal.gates_vlm import _NO_REDIRECT_OPENER, VLMJudge, validate_vlm_resolved_host
from imageseal.io import LoadedImage, PathSecurityError
from imageseal.plugins import EvalContext
from imageseal.policy import (
    FaceIdentityGateConfig,
    PolicyError,
    VLMJudgeGateConfig,
    load_policy,
    load_policy_text,
    load_preset,
)
from imageseal.runner import _validate_aux_path, evaluate_batch, run_batch_qa

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "eval"))
import eval_vlm_live  # noqa: E402


def _make_loaded(seed: int = 1, size: int = 128) -> LoadedImage:
    rng = np.random.default_rng(seed)
    rgb = rng.integers(30, 225, size=(size, size, 3), dtype=np.uint8)
    return LoadedImage(
        path=Path(f"cand_{seed}.png"),
        rgb=rgb,
        width=size,
        height=size,
        icc_converted=False,
        fmt="PNG",
    )


class TestConcurrencyAndConfigHardening(unittest.TestCase):
    def test_01_vlm_circuit_breaker_checked_inside_semaphore(self) -> None:
        """Queued workers must see _circuit_open once the in-flight worker trips the breaker."""
        cfg = VLMJudgeGateConfig(
            enabled=True,
            provider="openai_compat",
            model="gpt-4o-mini",
            max_concurrency=1,
            max_retries=0,
            circuit_breaker_threshold=1,
            max_vlm_calls=10,
        )
        transport_calls = 0
        lock = threading.Lock()

        def failing_transport(url: str, headers: dict[str, str], payload: dict[str, object], timeout: float) -> dict[str, object]:
            nonlocal transport_calls
            with lock:
                transport_calls += 1
            time.sleep(0.05)
            raise RuntimeError("simulated upstream 503")

        judge = VLMJudge(cfg, transport=failing_transport)
        pol = load_preset("story_physics_vlm")
        items = [EvalContext(candidate=_make_loaded(i), policy=pol, cand_luma=np.zeros((128, 128), dtype=np.float32)) for i in range(4)]

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-v172"}):
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(judge, items))

        self.assertEqual(transport_calls, 1)
        codes = [r.reason_code for r in results]
        self.assertEqual(codes.count("VLM_API_ERROR"), 1)
        self.assertEqual(codes.count("VLM_CIRCUIT_OPEN"), 3)

    def test_02_http_localhost_non_loopback_dns_rejected_and_proxy_disabled(self) -> None:
        # ProxyHandler({}) removes any default env-reading ProxyHandler from the opener
        active_proxy_handlers = [
            h for h in _NO_REDIRECT_OPENER.handlers if isinstance(h, urllib.request.ProxyHandler) and h.proxies
        ]
        self.assertEqual(active_proxy_handlers, [])

        fake_non_loopback = [(2, 1, 6, "", ("169.254.169.254", 8080))]
        with patch("socket.getaddrinfo", return_value=fake_non_loopback):
            with self.assertRaisesRegex(ValueError, "non-loopback"):
                validate_vlm_resolved_host("http://localhost:8080/v1/chat/completions")

        fake_loopback = [(2, 1, 6, "", ("127.0.0.1", 8080))]
        with patch("socket.getaddrinfo", return_value=fake_loopback):
            self.assertIsNone(validate_vlm_resolved_host("http://localhost:8080/v1/chat/completions"))

    def test_03_yaml_alias_bomb_and_size_cap_rejected(self) -> None:
        bomb = """version: "2.0"
name: &a "alias_test"
gates:
  resolution:
    enabled: true
  _extra: *a
"""
        with self.assertRaisesRegex(PolicyError, "alias"):
            load_policy_text(bomb)

        huge = 'version: "2.0"\nname: "' + ("x" * (1024 * 1024 + 64)) + '"\n'
        with self.assertRaisesRegex(PolicyError, "maximum size"):
            load_policy_text(huge)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_pol = root / "real.yaml"
            real_pol.write_text('version: "2.0"\nname: "ok"\n', encoding="utf-8")
            link_pol = root / "link.yaml"
            link_pol.symlink_to(real_pol)
            with self.assertRaises(PolicyError):
                load_policy(link_pol)

    def test_04_grandparent_symlink_blocked_in_comfyui_and_runner(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_dir = root / "real" / "sub"
            real_dir.mkdir(parents=True)
            model_file = real_dir / "model.onnx"
            model_file.write_bytes(b"fake-onnx")
            link_top = root / "link_top"
            link_top.symlink_to(root / "real")
            sneaky_path = link_top / "sub" / "model.onnx"

            with self.assertRaises(PathSecurityError):
                _validate_aux_path(sneaky_path, "reference")

            node = ImagesealBatchGate()
            batch = np.full((1, 64, 64, 3), 0.5, dtype=np.float32)
            with self.assertRaises(PathSecurityError):
                node.audit_batch(batch, policy_preset="t2i_batch_hygiene", model_path=str(sneaky_path))

    def test_05_eval_vlm_live_validates_custom_mode_without_system_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            labels = root / "labels.csv"
            labels.write_text("filename,label,reason\na.png,good,\n", encoding="utf-8")
            img_dir = root / "imgs"
            img_dir.mkdir()
            Image.fromarray(_make_loaded(1).rgb, mode="RGB").save(img_dir / "a.png")
            out_dir = root / "out"

            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-v172"}):
                rc = eval_vlm_live.main(
                    [
                        "--labels",
                        str(labels),
                        "--images-dir",
                        str(img_dir),
                        "--policy",
                        "story_physics_vlm",
                        "--provider",
                        "openai_compat",
                        "--check-mode",
                        "custom",
                        "--out",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 1)

    def test_06_face_identity_cast_zero_face_fails_closed(self) -> None:
        gate = FaceIdentityGate(FaceIdentityGateConfig(enabled=True))
        img = _make_loaded(7, size=128)
        with patch.object(gate, "_detect_filtered_faces", return_value=[]):
            with self.assertRaisesRegex(ValueError, "0 detectable faces"):
                gate._embed_reference_cast("alice", img)

    def test_07_policy_unwired_fields_removed_and_embedding_dedup_wired(self) -> None:
        with self.assertRaises(PolicyError):
            load_policy_text(
                """version: "2.0"
gates:
  onnx_embedding:
    enabled: false
    batch_size: 16
"""
            )

        with self.assertRaisesRegex(PolicyError, "onnx_embedding.enabled=true"):
            load_policy_text(
                """version: "2.0"
gates:
  near_duplicate:
    enabled: true
    embedding_verify_threshold: 0.9
  onnx_embedding:
    enabled: false
"""
            )

        pol = load_policy_text(
            """version: "2.0"
gates:
  resolution: { enabled: false }
  blur: { enabled: false }
  clipping: { enabled: false }
  flat_frame: { enabled: false }
  noise: { enabled: false }
  border_collage: { enabled: false }
  near_duplicate:
    enabled: true
    max_hamming_distance: 0
    embedding_verify_threshold: 0.95
  onnx_embedding:
    enabled: true
    required: false
"""
        )

        from imageseal.gates_l1 import GateResult

        class _FakeL2Gate:
            def embed_image(self, img: LoadedImage) -> np.ndarray:
                return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

            def evaluate(self, cand: LoadedImage, ref: LoadedImage) -> GateResult:
                return GateResult(gate="onnx_embedding", status="PASS", message="ok", metrics={"cosine": 1.0})

        c1 = _make_loaded(11, size=64)
        c2 = _make_loaded(22, size=64)
        with patch("imageseal.runner._init_l2_gate", return_value=_FakeL2Gate()):
            res = evaluate_batch([c1, c2], pol, references=c1)
        self.assertEqual(res.results[0]["status"], "PASS")
        self.assertEqual(res.results[1]["status"], "REJECT")
        dup_gate = [g for g in res.results[1]["gates"] if g["gate"] == "near_duplicate"][0]
        self.assertEqual(dup_gate["metrics"].get("duplicate_type"), "SEMANTIC_NEAR")

    def test_08_active_l3_disk_batch_reloads_on_demand_and_skips_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            # 1 tiny image (rejected by resolution) + 1 clean sharp structured image
            from PIL import ImageDraw

            Image.fromarray(_make_loaded(1, size=64).rgb, mode="RGB").save(in_dir / "01_tiny.png")
            yy, xx = np.mgrid[:512, :512].astype(np.float32)
            r = (60 + 130 * (xx / 512.0)).clip(30, 225)
            g = (190 - 110 * (yy / 512.0)).clip(30, 225)
            b = (80 + 110 * (1.0 - (xx + yy) / 1024.0)).clip(30, 225)
            good_pil = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")
            draw = ImageDraw.Draw(good_pil)
            for k in range(40, 480, 48):
                draw.rectangle([k, k, k + 30, k + 30], outline=(240, 240, 240), width=3)
            good_pil.save(in_dir / "02_good.png")

            from dataclasses import replace

            base_pol = load_preset("story_physics_vlm")
            pol = replace(base_pol, vlm_judge=replace(base_pol.vlm_judge, provider="openai_compat", model="gpt-4o-mini"))
            seen_names: list[str] = []

            def _fake_transport(url: str, headers: dict[str, str], payload: dict[str, object], timeout: float) -> dict[str, object]:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": '{"status":"PASS","reason_code":null,"confidence":0.95,"issues":[],"summary":"ok"}'
                            }
                        }
                    ]
                }

            judge = VLMJudge(pol.vlm_judge, transport=_fake_transport)

            def _spy_judge(ctx: EvalContext) -> object:
                seen_names.append(ctx.candidate.path.name)
                return judge(ctx)

            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-v172"}):
                summary = run_batch_qa(in_dir, out_dir, pol, route_mode="none", workers=1, vlm_judge=_spy_judge)

            self.assertEqual(summary.total, 2)
            self.assertEqual(summary.rejected, 1)
            self.assertEqual(summary.passed, 1)
            self.assertEqual(seen_names, ["02_good.png"])


if __name__ == "__main__":
    unittest.main()
