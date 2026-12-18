"""Regression tests for Imageseal Imageseal Goldfish blind-review sealing of face_identity."""

from __future__ import annotations

import io
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from imageseal import (
    DecisionEngine,
    FaceBox,
    FaceIdentityGate,
    FaceIdentityGateConfig,
    PathSecurityError,
    PolicyError,
    evaluate_batch,
    extract_dimensions,
    load_policy_text,
    load_preset,
    run_batch_qa,
)
from imageseal.cli import main as cli_main
from imageseal.gates_face import _align_face_5pt, _best_one_to_one_assignment
from tests.test_face_identity import _make_loaded_image, _save_textured_png


def _build_const_outputs_onnx(
    path: Path,
    in_dims: list[int],
    outputs: list[tuple[str, np.ndarray]],
) -> Path:
    """Build a valid minimal ONNX model (opset 11) that emits fixed float32 Constant tensors."""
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

    def _vi(name: str, dims: list[int]) -> bytes:
        shape = b"".join(_len_delim(1, _int64(1, d)) for d in dims)
        t_type = _int64(1, 1) + _len_delim(2, shape)  # FLOAT=1
        return _str(1, name) + _len_delim(2, _len_delim(1, t_type))

    def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        dims_b = b"".join(_int64(1, d) for d in a.shape)
        # data_type=2 (FLOAT=1), name=8, raw_data=9
        return dims_b + _int64(2, 1) + _str(8, name) + _len_delim(9, a.tobytes())

    nodes = []
    vi_outs = []
    for idx, (out_name, arr) in enumerate(outputs):
        tp = _tensor_proto(f"c_{idx}", arr)
        # AttributeProto: name=1 ("value"), t=5, type=20 (TENSOR=4)
        attr = _str(1, "value") + _len_delim(5, tp) + _int64(20, 4)
        # NodeProto: output=2, op_type=4 ("Constant"), attribute=5
        node = _str(2, out_name) + _str(4, "Constant") + _len_delim(5, attr)
        nodes.append(_len_delim(1, node))
        vi_outs.append(_len_delim(12, _vi(out_name, list(arr.shape))))

    vi_in = _len_delim(11, _vi("input", in_dims))
    graph = b"".join(nodes) + _str(2, "const_det") + vi_in + b"".join(vi_outs)
    opset = _int64(2, 11)
    model = _int64(1, 7) + _len_delim(7, graph) + _len_delim(8, opset)
    path.write_bytes(model)
    return path


class TestV216GoldfishFaceSealing(unittest.TestCase):
    def test_scrfd_9_output_real_onnx_with_5pt_alignment(self) -> None:
        """Real onnxruntime SCRFD 9-output detector (strides 8/16/32 + 5pt kps) decodes boxes & landmarks."""
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")

        # Input 64x64 -> grids 8x8 (64), 4x4 (16), 2x2 (4), 1 anchor per cell
        s8 = np.zeros((64, 1), dtype=np.float32)
        s16 = np.zeros((16, 1), dtype=np.float32)
        s32 = np.zeros((4, 1), dtype=np.float32)
        b8 = np.zeros((64, 4), dtype=np.float32)
        b16 = np.zeros((16, 4), dtype=np.float32)
        b32 = np.zeros((4, 4), dtype=np.float32)
        k8 = np.zeros((64, 10), dtype=np.float32)
        k16 = np.zeros((16, 10), dtype=np.float32)
        k32 = np.zeros((4, 10), dtype=np.float32)

        # Place two faces on stride-16 grid (4x4): cell (1,1) -> center (16,16) and cell (3,1) -> center (48,16)
        # On 512x512 image with 64x64 letterbox, scale = 64/512 = 0.125 -> (16,16) maps to (128,128)
        idx1 = 1 * 4 + 1
        idx2 = 1 * 4 + 3
        s16[idx1, 0] = 0.95
        b16[idx1] = [0.75, 0.75, 0.75, 0.75]  # +-12 in 64px -> +-96 in 512px (192px wide)
        k16[idx1] = [-0.25, -0.20, 0.25, -0.20, 0.0, 0.0, -0.20, 0.25, 0.20, 0.25]

        s16[idx2, 0] = 0.92
        b16[idx2] = [0.75, 0.75, 0.75, 0.75]
        k16[idx2] = [-0.25, -0.20, 0.25, -0.20, 0.0, 0.0, -0.20, 0.25, 0.20, 0.25]

        outputs = [
            ("s8", s8), ("s16", s16), ("s32", s32),
            ("b8", b8), ("b16", b16), ("b32", b32),
            ("k8", k8), ("k16", k16), ("k32", k32),
        ]
        with tempfile.TemporaryDirectory() as td:
            det_p = _build_const_outputs_onnx(Path(td) / "scrfd.onnx", [1, 3, 64, 64], outputs)
            cand = _make_loaded_image(width=512, height=512)
            cfg = FaceIdentityGateConfig(
                enabled=True,
                detector_arch="auto",
                detector_model_path=str(det_p),
                detector_input_size=64,
                recognizer_input_size=112,
            )
            aligned_shapes: list[tuple[int, ...]] = []

            def _embed(patch: np.ndarray) -> np.ndarray:
                aligned_shapes.append(patch.shape)
                return np.array([1.0, 0.0, 0.0], dtype=np.float32)

            gate = FaceIdentityGate(cfg, embedder=_embed)
            self.assertIsNone(gate._load_error)
            res = gate.evaluate(cand)
            self.assertEqual(res.status, "REJECT")
            self.assertEqual(res.reason_code, "DUPLICATE_IDENTITY_IN_FRAME")
            self.assertEqual(res.metrics["faces_detected"], 2)
            # Both faces were 5-point aligned to exact 112x112x3
            self.assertEqual(aligned_shapes, [(112, 112, 3), (112, 112, 3)])

    def test_ultraface_2_output_real_onnx(self) -> None:
        """Real onnxruntime UltraFace 2-output detector decodes normalized boxes cleanly."""
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")

        scores = np.array([[[0.05, 0.95], [0.08, 0.92]]], dtype=np.float32)
        boxes = np.array([[[0.10, 0.10, 0.35, 0.35], [0.55, 0.10, 0.80, 0.35]]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            det_p = _build_const_outputs_onnx(
                Path(td) / "ultraface.onnx",
                [1, 3, 64, 64],
                [("scores", scores), ("boxes", boxes)],
            )
            cand = _make_loaded_image(width=512, height=512)
            cfg = FaceIdentityGateConfig(
                enabled=True,
                detector_arch="auto",
                detector_model_path=str(det_p),
                detector_input_size=64,
            )
            vecs = [np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)]
            idx = {"n": 0}

            def _embed(_: np.ndarray) -> np.ndarray:
                v = vecs[idx["n"]]
                idx["n"] += 1
                return v

            gate = FaceIdentityGate(cfg, embedder=_embed)
            res = gate.evaluate(cand)
            self.assertEqual(res.status, "PASS")
            self.assertEqual(res.metrics["faces_detected"], 2)

    def test_unrecognized_detector_output_fails_closed_never_silent_pass(self) -> None:
        """Incompatible ONNX detector output shape MUST fail closed to INFERENCE_ERROR, never silent PASS."""
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")

        # Bad single output shape (10, 2) — not a valid xyxy_score (>=5)
        bad_out = np.zeros((10, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            det_p = _build_const_outputs_onnx(Path(td) / "bad_det.onnx", [1, 3, 64, 64], [("bad", bad_out)])
            cand = _make_loaded_image()
            cfg = FaceIdentityGateConfig(
                enabled=True,
                required=False,
                detector_model_path=str(det_p),
                detector_input_size=64,
            )
            gate = FaceIdentityGate(cfg, embedder=lambda _: np.array([1.0, 0.0], dtype=np.float32))
            err = io.StringIO()
            with redirect_stderr(err):
                res = gate.evaluate(cand)
            self.assertEqual(res.status, "REVIEW")
            self.assertEqual(res.reason_code, "INFERENCE_ERROR")
            self.assertIn("Unsupported detector output shape", res.message)

    def test_hungarian_assignment_fast_on_tied_8x12_and_exact_on_10x12(self) -> None:
        """O(n^3) Hungarian avoids exponential DFS hang on tied (8, 12) and stays exact for n_cast > 8."""
        tied = np.full((8, 12), 0.5, dtype=np.float32)
        t0 = time.perf_counter()
        res_tied = _best_one_to_one_assignment(tied)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 100.0)
        self.assertEqual(len({col for col, _ in res_tied.values()}), 8)

        # 10x12 rectangular exactness check (diagonal dominant)
        mat = np.full((10, 12), 0.1, dtype=np.float32)
        for i in range(10):
            mat[i, i + 1] = 0.95
        res_10 = _best_one_to_one_assignment(mat)
        for i in range(10):
            self.assertEqual(res_10[i][0], i + 1)
            self.assertAlmostEqual(res_10[i][1], 0.95, places=4)

    def test_cast_rejected_when_face_identity_disabled(self) -> None:
        """--cast / cast_references must raise PolicyError (exit 1) when face_identity.enabled is false."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            in_dir.mkdir()
            _save_textured_png(in_dir / "shot.png", seed=3)
            ref_hcx = _save_textured_png(root / "hcx.png", seed=5)

            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = cli_main([
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "t2i_batch_hygiene",
                    "--cast", f"HCX={ref_hcx}",
                    "--out", str(root / "out"),
                ])
            self.assertEqual(rc, 1)
            self.assertIn("face_identity.enabled is false", err_buf.getvalue())

            with self.assertRaises(PolicyError):
                evaluate_batch(
                    [_make_loaded_image()],
                    load_preset("t2i_batch_hygiene"),
                    cast_references={"HCX": _make_loaded_image(seed=2)},
                )

    def test_grandparent_symlink_and_cast_traversal_blocked(self) -> None:
        """Grandparent symlink dirs (models & --cast) and '..' in --cast paths are rejected even without ORT."""
        import imageseal.gates_face as gf_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside = root / "outside"
            (outside / "sub").mkdir(parents=True)
            real_m = outside / "sub" / "model.onnx"
            real_m.write_bytes(b"dummy")
            _save_textured_png(outside / "sub" / "hcx.png", seed=5)
            sym_dir = root / "sym_dir"
            os.symlink(outside, sym_dir)
            sneaky_model = sym_dir / "sub" / "model.onnx"
            sneaky_cast = sym_dir / "sub" / "hcx.png"

            # Direct FaceIdentityGate must block grandparent symlink both with and without onnxruntime
            cfg = FaceIdentityGateConfig(enabled=True, detector_model_path=str(sneaky_model))
            with self.assertRaises(PathSecurityError):
                FaceIdentityGate(cfg, embedder=lambda _: np.array([1.0, 0.0], dtype=np.float32))
            orig_ort = gf_mod.ORT_AVAILABLE
            try:
                gf_mod.ORT_AVAILABLE = False
                with self.assertRaises(PathSecurityError):
                    FaceIdentityGate(cfg, embedder=lambda _: np.array([1.0, 0.0], dtype=np.float32))
            finally:
                gf_mod.ORT_AVAILABLE = orig_ort

            # run_batch_qa cast_references with grandparent symlink must raise PathSecurityError
            in_dir = root / "in"
            in_dir.mkdir()
            _save_textured_png(in_dir / "shot.png", seed=3)
            _save_textured_png(root / "hcx.png", seed=5)
            with self.assertRaises(PathSecurityError):
                run_batch_qa(
                    input_path=in_dir,
                    output_dir=root / "out_sym",
                    policy=load_preset("multi_person_story_qa"),
                    cast_references={"HCX": sneaky_cast},
                    route_mode="none",
                )

            # CLI --cast with grandparent symlink must fail with exit 1
            err_sym = io.StringIO()
            with redirect_stderr(err_sym):
                rc_sym = cli_main([
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "multi_person_story_qa",
                    "--cast", f"HCX={sneaky_cast}",
                    "--out", str(root / "out_cli_sym"),
                ])
            self.assertEqual(rc_sym, 1)
            self.assertIn("Symlink", err_sym.getvalue())

            # CLI --cast with '..' traversal must fail with exit 1
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = cli_main([
                    "audit",
                    "--input", str(in_dir),
                    "--policy", "multi_person_story_qa",
                    "--cast", f"HCX={in_dir}/../hcx.png",
                    "--out", str(root / "out"),
                ])
            self.assertEqual(rc, 1)

    def test_dual_defect_surfaces_both_reason_codes_and_entity_consistency(self) -> None:
        """Simultaneous Check A clone + Check B mismatch reports BOTH codes and populates entity_consistency."""
        cand = _make_loaded_image(name="dual.png")
        ref_hcx = _make_loaded_image(seed=10, name="hcx.png")
        ref_zx = _make_loaded_image(seed=20, name="zx.png")
        # Both faces in cand look like HCX (red); ZX (green) is missing/drifted
        cand.rgb[:, :] = [250, 0, 0]
        ref_hcx.rgb[:, :] = [250, 0, 0]
        ref_zx.rgb[:, :] = [0, 250, 0]

        boxes = [FaceBox(40, 40, 160, 160, 0.95), FaceBox(260, 40, 380, 160, 0.94)]
        gate = FaceIdentityGate(
            FaceIdentityGateConfig(enabled=True),
            detector=lambda img: boxes if img.path.name == "dual.png" else [FaceBox(40, 40, 200, 200, 0.99)],
            embedder=lambda crop: crop.mean(axis=(0, 1)).astype(np.float32),
        )
        res = gate.evaluate(cand, cast_references={"HCX": ref_hcx, "ZX": ref_zx})
        decision = DecisionEngine().decide([res])
        self.assertEqual(decision.status, "REJECT")
        self.assertIn("DUPLICATE_IDENTITY_IN_FRAME", decision.reason_codes)
        self.assertIn("CHARACTER_IDENTITY_MISMATCH", decision.reason_codes)
        dims = extract_dimensions([res])
        self.assertIsNotNone(dims["entity_consistency"])
        self.assertAlmostEqual(dims["entity_consistency"], 0.0, places=3)

    def test_out_of_bounds_boxes_dropped_and_stderr_warn_deduped_and_workers_2(self) -> None:
        """Out-of-bounds boxes never trigger full-frame false clones; stderr warns once per batch; workers=2 safe."""
        cand = _make_loaded_image(width=512, height=512)
        oob_boxes = [FaceBox(600, 600, 700, 700, 0.95), FaceBox(750, 600, 850, 700, 0.95)]
        gate = FaceIdentityGate(
            FaceIdentityGateConfig(enabled=True),
            detector=lambda _: oob_boxes,
            embedder=lambda _: np.array([1.0, 0.0], dtype=np.float32),
        )
        res = gate.evaluate(cand)
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.metrics["faces_detected"], 0)

        # Single stderr warning across a 3-image batch with workers=2
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            in_dir.mkdir()
            for i in range(3):
                _save_textured_png(in_dir / f"s_{i}.png", seed=i + 1)
            ref_hcx = _save_textured_png(root / "hcx.png", seed=9)
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                summary = run_batch_qa(
                    input_path=in_dir,
                    output_dir=root / "out",
                    policy=load_preset("multi_person_story_qa"),
                    cast_references={"HCX": ref_hcx},
                    route_mode="none",
                    workers=2,
                )
            self.assertEqual(summary.reviewed, 3)
            # Warning emitted once per gate instance, not 3 times
            self.assertEqual(err_buf.getvalue().count("[imageseal] WARNING:"), 1)

    def test_max_faces_one_allowed_for_solo_cast_policy_and_5pt_align_helper(self) -> None:
        yml = """
name: solo_cast
gates:
  face_identity:
    enabled: true
    check_clones: false
    max_faces: 1
"""
        policy = load_policy_text(yml)
        self.assertEqual(policy.face_identity.max_faces, 1)

        img = _make_loaded_image(width=256, height=256)
        lm = ((90.0, 100.0), (160.0, 100.0), (125.0, 135.0), (100.0, 175.0), (150.0, 175.0))
        aligned = _align_face_5pt(img.rgb, lm, (112, 112))
        self.assertIsNotNone(aligned)
        assert aligned is not None
        self.assertEqual(aligned.shape, (112, 112, 3))


if __name__ == "__main__":
    unittest.main()
