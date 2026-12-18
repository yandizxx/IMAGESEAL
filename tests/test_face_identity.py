"""Tests for Imageseal Imageseal optional CPU-ONNX Multi-Person Face Identity Gate (Check A + Check B)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from imageseal import (
    DecisionEngine,
    FaceBox,
    FaceIdentityGate,
    FaceIdentityGateConfig,
    LoadedImage,
    PathSecurityError,
    PolicyError,
    evaluate_batch,
    list_presets,
    load_policy_text,
    load_preset,
)
from imageseal.cli import main as cli_main


def _make_loaded_image(
    width: int = 512,
    height: int = 512,
    seed: int = 1,
    name: str = "cand.png",
) -> LoadedImage:
    # Crisp deterministic geometric texture so L1 blur/flat/noise/border gates all PASS cleanly
    yy, xx = np.mgrid[0:height, 0:width]
    phase = float(seed) * 0.37
    base = (
        128.0
        + 55.0 * np.sin(xx / 9.0 + phase) * np.cos(yy / 11.0 + phase)
        + 25.0 * np.sin((xx + yy) / 17.0)
    )
    # Add crisp non-grid diagonal/square step edges so Laplacian sharpness passes cleanly
    checker = (((xx + yy + seed * 13) // 18) % 2) * 55.0 - 27.5
    base = base + checker
    r = np.clip(base, 20, 235).astype(np.uint8)
    g = np.clip(base * 0.95 + 10, 20, 235).astype(np.uint8)
    b = np.clip(base * 0.90 + 15, 20, 235).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    return LoadedImage(
        path=Path(name),
        rgb=rgb,
        alpha=None,
        width=width,
        height=height,
        fmt="PNG",
        icc_converted=False,
        icc_status="srgb_assumed",
    )


def _save_textured_png(path: Path, width: int = 512, height: int = 512, seed: int = 1) -> Path:
    img = _make_loaded_image(width=width, height=height, seed=seed, name=path.name)
    Image.fromarray(img.rgb, mode="RGB").save(path, format="PNG")
    return path


def _build_minimal_onnx_identity_model(path: Path, size: int = 16) -> Path:
    """Build a valid minimal ONNX model (opset 11, Identity: [1,3,S,S] -> [1,3,S,S]) without needing the `onnx` pkg."""
    def _varint(val: int) -> bytes:
        out = bytearray()
        while True:
            b = val & 0x7F
            val >>= 7
            if val:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
        return bytes(out)

    def _tag(field_no: int, wire_type: int) -> bytes:
        return _varint((field_no << 3) | wire_type)

    def _len_delim(field_no: int, payload: bytes) -> bytes:
        return _tag(field_no, 2) + _varint(len(payload)) + payload

    def _int64(field_no: int, val: int) -> bytes:
        return _tag(field_no, 0) + _varint(val)

    def _str(field_no: int, text: str) -> bytes:
        return _len_delim(field_no, text.encode("utf-8"))

    def _dim(val: int) -> bytes:
        return _int64(1, val)  # TensorShapeProto.Dimension.dim_value = 1

    def _tensor_value_info(name: str, dims: list[int]) -> bytes:
        shape = b"".join(_len_delim(1, _dim(d)) for d in dims)  # TensorShapeProto.dim = 1
        # TypeProto.Tensor: elem_type=1 (FLOAT), shape=2
        tensor_type = _int64(1, 1) + _len_delim(2, shape)
        # TypeProto: tensor_type=1
        type_proto = _len_delim(1, tensor_type)
        # ValueInfoProto: name=1, type=2
        return _str(1, name) + _len_delim(2, type_proto)

    # NodeProto: input=1, output=2, op_type=4
    node = _str(1, "x") + _str(2, "y") + _str(4, "Identity")
    vi_in = _tensor_value_info("x", [1, 3, size, size])
    vi_out = _tensor_value_info("y", [1, 3, size, size])
    # GraphProto: node=1, name=2, input=11, output=12
    graph = _len_delim(1, node) + _str(2, "tiny_face_rec") + _len_delim(11, vi_in) + _len_delim(12, vi_out)
    # OperatorSetIdProto: domain=1 (""), version=2 (11)
    opset = _int64(2, 11)
    # ModelProto: ir_version=1 (7), graph=7, opset_import=8
    model = _int64(1, 7) + _len_delim(7, graph) + _len_delim(8, opset)
    path.write_bytes(model)
    return path


class TestFaceIdentityGateUnit(unittest.TestCase):
    def test_check_a_clone_reject_and_reroll(self) -> None:
        cand = _make_loaded_image()
        cfg = FaceIdentityGateConfig(enabled=True)
        boxes = [
            FaceBox(40, 40, 160, 160, score=0.95),
            FaceBox(260, 40, 380, 160, score=0.92),
        ]
        # Identical face embeddings -> cosine = 1.0 >= 0.60 -> REJECT
        same_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        gate = FaceIdentityGate(cfg, detector=lambda _: boxes, embedder=lambda _: same_vec)
        res = gate.evaluate(cand)
        self.assertEqual(res.status, "REJECT")
        self.assertEqual(res.reason_code, "DUPLICATE_IDENTITY_IN_FRAME")
        self.assertTrue(res.hard_gate)
        self.assertAlmostEqual(res.metrics["max_pair_cosine"], 1.0, places=3)

        decision = DecisionEngine().decide([res])
        self.assertEqual(decision.status, "REJECT")
        self.assertTrue(decision.recommend_reroll)
        self.assertTrue(any("cloning" in h.lower() for h in decision.remediation_hints))

    def test_check_a_borderline_review(self) -> None:
        cand = _make_loaded_image()
        cfg = FaceIdentityGateConfig(enabled=True, clone_review_cosine=0.48, clone_reject_cosine=0.60)
        boxes = [
            FaceBox(40, 40, 160, 160, score=0.95),
            FaceBox(260, 40, 380, 160, score=0.92),
        ]
        vecs = [
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.52, np.sqrt(1.0 - 0.52**2), 0.0], dtype=np.float32),
        ]
        calls = {"n": 0}

        def _embed(_: np.ndarray) -> np.ndarray:
            v = vecs[calls["n"] % len(vecs)]
            calls["n"] += 1
            return v

        gate = FaceIdentityGate(cfg, detector=lambda _: boxes, embedder=_embed)
        res = gate.evaluate(cand)
        self.assertEqual(res.status, "REVIEW")
        self.assertEqual(res.reason_code, "DUPLICATE_IDENTITY_IN_FRAME")
        self.assertFalse(res.hard_gate)

    def test_check_a_distinct_faces_pass(self) -> None:
        cand = _make_loaded_image()
        cfg = FaceIdentityGateConfig(enabled=True)
        boxes = [
            FaceBox(40, 40, 160, 160, score=0.95),
            FaceBox(260, 40, 380, 160, score=0.92),
        ]
        vecs = [
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        ]
        calls = {"n": 0}

        def _embed(_: np.ndarray) -> np.ndarray:
            v = vecs[calls["n"]]
            calls["n"] += 1
            return v

        gate = FaceIdentityGate(cfg, detector=lambda _: boxes, embedder=_embed)
        res = gate.evaluate(cand)
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.metrics["faces_detected"], 2)
        self.assertAlmostEqual(res.metrics["max_pair_cosine"], 0.0, places=3)

    def test_nms_merges_overlapping_boxes_on_single_face(self) -> None:
        cand = _make_loaded_image()
        cfg = FaceIdentityGateConfig(enabled=True, nms_iou_threshold=0.45)
        # Two heavily overlapping boxes on the SAME face -> NMS merges to 1 face -> PASS
        boxes = [
            FaceBox(100, 100, 220, 220, score=0.95),
            FaceBox(105, 102, 225, 222, score=0.88),
        ]
        gate = FaceIdentityGate(cfg, detector=lambda _: boxes, embedder=lambda _: np.array([1.0, 0.0], dtype=np.float32))
        res = gate.evaluate(cand)
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.metrics["faces_detected"], 1)

    def test_tiny_and_low_score_boxes_filtered(self) -> None:
        cand = _make_loaded_image()
        cfg = FaceIdentityGateConfig(enabled=True, min_det_score=0.65, min_face_px=40)
        boxes = [
            FaceBox(40, 40, 160, 160, score=0.95),
            FaceBox(260, 40, 285, 65, score=0.99),   # 25px < 40px -> filtered
            FaceBox(320, 40, 440, 160, score=0.40),  # score 0.40 < 0.65 -> filtered
        ]
        gate = FaceIdentityGate(cfg, detector=lambda _: boxes, embedder=lambda _: np.array([1.0, 0.0], dtype=np.float32))
        res = gate.evaluate(cand)
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.metrics["faces_detected"], 1)

    def test_check_b_cast_both_match_pass(self) -> None:
        cand = _make_loaded_image(name="scene.png")
        ref_hcx = _make_loaded_image(seed=10, name="hcx.png")
        ref_zx = _make_loaded_image(seed=20, name="zx.png")
        # Paint distinct color signatures in left/right regions so embedder maps deterministically
        cand.rgb[15:185, 15:185] = [250, 0, 0]      # HCX region (pure red, covers 15% crop margin)
        cand.rgb[15:185, 235:405] = [0, 250, 0]     # ZX region (pure green, covers 15% crop margin)
        ref_hcx.rgb[:, :] = [250, 0, 0]
        ref_zx.rgb[:, :] = [0, 250, 0]

        def _det(img: LoadedImage) -> list[FaceBox]:
            if img.path.name == "scene.png":
                return [
                    FaceBox(40, 40, 160, 160, score=0.95),
                    FaceBox(260, 40, 380, 160, score=0.94),
                ]
            return [FaceBox(40, 40, 200, 200, score=0.99)]

        def _embed(crop: np.ndarray) -> np.ndarray:
            return crop.mean(axis=(0, 1)).astype(np.float32)

        gate = FaceIdentityGate(FaceIdentityGateConfig(enabled=True), detector=_det, embedder=_embed)
        res = gate.evaluate(cand, cast_references={"HCX": ref_hcx, "ZX": ref_zx})
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.metrics["mismatched_cast"], [])
        self.assertGreater(res.metrics["cast_matches"]["HCX"]["cosine"], 0.95)
        self.assertGreater(res.metrics["cast_matches"]["ZX"]["cosine"], 0.95)

    def test_check_b_single_character_drift_rejects_like_fig_09_6(self) -> None:
        """Simulates 图 09-6: HCX matches, ZX drifted to a completely different woman -> REJECT."""
        cand = _make_loaded_image(name="fig_09_6.png")
        ref_hcx = _make_loaded_image(seed=10, name="hcx.png")
        ref_zx = _make_loaded_image(seed=20, name="zx.png")
        cand.rgb[40:160, 40:160] = [250, 0, 0]      # HCX matches
        cand.rgb[40:160, 260:380] = [0, 0, 250]     # Stranger instead of ZX (blue vs green -> cosine=0)
        ref_hcx.rgb[:, :] = [250, 0, 0]
        ref_zx.rgb[:, :] = [0, 250, 0]

        def _det(img: LoadedImage) -> list[FaceBox]:
            if img.path.name == "fig_09_6.png":
                return [
                    FaceBox(40, 40, 160, 160, score=0.95),
                    FaceBox(260, 40, 380, 160, score=0.94),
                ]
            return [FaceBox(40, 40, 200, 200, score=0.99)]

        def _embed(crop: np.ndarray) -> np.ndarray:
            return crop.mean(axis=(0, 1)).astype(np.float32)

        gate = FaceIdentityGate(FaceIdentityGateConfig(enabled=True), detector=_det, embedder=_embed)
        res = gate.evaluate(cand, cast_references={"HCX": ref_hcx, "ZX": ref_zx})
        self.assertEqual(res.status, "REJECT")
        self.assertEqual(res.reason_code, "CHARACTER_IDENTITY_MISMATCH")
        self.assertEqual(res.metrics["mismatched_cast"], ["ZX"])
        self.assertTrue(DecisionEngine().decide([res]).recommend_reroll)

    def test_check_b_one_to_one_exclusivity_missing_second_person(self) -> None:
        cand = _make_loaded_image(name="solo.png")
        ref_hcx = _make_loaded_image(seed=10, name="hcx.png")
        ref_zx = _make_loaded_image(seed=20, name="zx.png")
        cand.rgb[:, :] = [250, 0, 0]
        ref_hcx.rgb[:, :] = [250, 0, 0]
        ref_zx.rgb[:, :] = [250, 0, 0]  # Even if refs were similar, only 1 face exists in frame

        gate = FaceIdentityGate(
            FaceIdentityGateConfig(enabled=True),
            detector=lambda _: [FaceBox(40, 40, 160, 160, score=0.95)],
            embedder=lambda crop: crop.mean(axis=(0, 1)).astype(np.float32),
        )
        res = gate.evaluate(cand, cast_references={"HCX": ref_hcx, "ZX": ref_zx})
        self.assertEqual(res.status, "REJECT")
        self.assertEqual(res.reason_code, "CHARACTER_IDENTITY_MISMATCH")
        self.assertEqual(len(res.metrics["mismatched_cast"]), 1)

    def test_fail_closed_missing_model_review_and_required_reject(self) -> None:
        cand = _make_loaded_image()
        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            gate_opt = FaceIdentityGate(FaceIdentityGateConfig(enabled=True, required=False))
            res_opt = gate_opt.evaluate(cand)
        self.assertEqual(res_opt.status, "REVIEW")
        self.assertEqual(res_opt.reason_code, "MODEL_UNAVAILABLE")
        self.assertIn("face_identity", stderr_buf.getvalue())

        gate_req = FaceIdentityGate(FaceIdentityGateConfig(enabled=True, required=True))
        res_req = gate_req.evaluate(cand)
        self.assertEqual(res_req.status, "REJECT")
        self.assertEqual(res_req.reason_code, "MODEL_UNAVAILABLE")
        self.assertTrue(res_req.hard_gate)

    def test_real_onnxruntime_recognizer_inference(self) -> None:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")

        with tempfile.TemporaryDirectory() as td:
            model_p = _build_minimal_onnx_identity_model(Path(td) / "rec.onnx", size=16)
            cand = _make_loaded_image()
            # Two crops with identical pixels -> real ONNX Identity session -> cosine = 1.0 -> REJECT
            cand.rgb[40:120, 40:120] = [200, 80, 40]
            cand.rgb[40:120, 240:320] = [200, 80, 40]
            cfg = FaceIdentityGateConfig(
                enabled=True,
                recognizer_model_path=str(model_p),
                recognizer_input_size=16,
            )
            boxes = [
                FaceBox(45, 45, 115, 115, score=0.95),
                FaceBox(245, 45, 315, 115, score=0.95),
            ]
            gate = FaceIdentityGate(cfg, detector=lambda _: boxes)
            self.assertIsNone(gate._load_error)
            res = gate.evaluate(cand)
            self.assertEqual(res.status, "REJECT")
            self.assertEqual(res.reason_code, "DUPLICATE_IDENTITY_IN_FRAME")
            self.assertGreaterEqual(res.metrics["max_pair_cosine"], 0.99)


class TestFaceIdentityPolicyAndCLI(unittest.TestCase):
    def test_preset_multi_person_story_qa_registered_and_valid(self) -> None:
        presets = list_presets()
        self.assertIn("multi_person_story_qa", presets)
        self.assertIn("face_identity", presets["multi_person_story_qa"]["enabled_gates"])
        policy = load_preset("multi_person_story_qa")
        self.assertTrue(policy.face_identity.enabled)
        self.assertFalse(policy.face_identity.required)

    def test_policy_validation_bounds_and_traversal(self) -> None:
        bad_clone = """
name: bad
gates:
  face_identity:
    enabled: true
    clone_review_cosine: 0.70
    clone_reject_cosine: 0.60
"""
        with self.assertRaises(PolicyError):
            load_policy_text(bad_clone)

        bad_cast = """
name: bad
gates:
  face_identity:
    enabled: true
    cast_reject_cosine: 0.55
    cast_review_cosine: 0.40
"""
        with self.assertRaises(PolicyError):
            load_policy_text(bad_cast)

        bad_path = """
name: bad
gates:
  face_identity:
    enabled: true
    recognizer_model_path: "../evil.onnx"
"""
        with self.assertRaises(PolicyError):
            load_policy_text(bad_path)

    def test_symlink_model_path_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_m = root / "real.onnx"
            real_m.write_bytes(b"dummy")
            sym_m = root / "sym.onnx"
            os.symlink(real_m, sym_m)
            cand = _make_loaded_image()
            policy = load_preset("multi_person_story_qa")
            policy = replace(
                policy,
                face_identity=replace(policy.face_identity, recognizer_model_path=str(sym_m)),
            )
            with self.assertRaises(PathSecurityError):
                evaluate_batch([cand], policy)

    def test_cli_cast_and_fail_closed_review_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            in_dir.mkdir()
            _save_textured_png(in_dir / "shot_01.png", seed=7)
            ref_hcx = _save_textured_png(root / "hcx.png", seed=11)
            ref_zx = _save_textured_png(root / "zx.png", seed=13)
            out1 = root / "out1"
            out2 = root / "out2"

            # Without --fail-on-review, missing ONNX model routes to REVIEW -> exit 0
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc1 = cli_main([
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "multi_person_story_qa",
                    "--out", str(out1),
                    "--cast", f"HCX={ref_hcx}",
                    "--cast", f"ZX={ref_zx}",
                    "--route", "none",
                ])
            self.assertEqual(rc1, 0)
            report = json.loads((out1 / "qa_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["reviewed"], 1)
            self.assertEqual(report["results"][0]["reason_codes"], ["MODEL_UNAVAILABLE"])

            # With --fail-on-review -> exit 2
            with redirect_stderr(io.StringIO()):
                rc2 = cli_main([
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "multi_person_story_qa",
                    "--out", str(out2),
                    "--cast", f"HCX={ref_hcx}",
                    "--route", "none",
                    "--fail-on-review",
                ])
            self.assertEqual(rc2, 2)

            # Malformed --cast (missing '=') -> exit 1
            with redirect_stderr(io.StringIO()):
                rc3 = cli_main([
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "multi_person_story_qa",
                    "--out", str(root / "out3"),
                    "--cast", "BADFORMAT",
                ])
            self.assertEqual(rc3, 1)


if __name__ == "__main__":
    unittest.main()
