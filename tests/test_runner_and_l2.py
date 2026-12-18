import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

try:
    import onnxruntime  # noqa: F401

    HAS_ORT = True
except ImportError:
    HAS_ORT = False

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HAS_HEIF = True
except ImportError:
    HAS_HEIF = False

from imageseal.cli import main as cli_main
from imageseal.gates_l1 import check_windowed_ssim
from imageseal.gates_l2 import ONNXEmbeddingGate
from imageseal.io import LoadedImage
from imageseal.policy import (
    BlurGateConfig,
    ClippingGateConfig,
    MaskLockGateConfig,
    ONNXEmbeddingConfig,
    PolicyConfig,
    ResolutionGateConfig,
    WindowedSSIMConfig,
)
from imageseal.runner import run_batch_qa


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_tag(field_num: int, wire_type: int) -> bytes:
    return _pb_varint((field_num << 3) | wire_type)


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _pb_tag(field_num, 2) + _pb_varint(len(data)) + data


def _pb_str(field_num: int, s: str) -> bytes:
    return _pb_bytes(field_num, s.encode("utf-8"))


def _pb_int(field_num: int, v: int) -> bytes:
    return _pb_tag(field_num, 0) + _pb_varint(v)


def _write_minimal_gap_onnx(path: Path, size: int = 16) -> None:
    """Write a valid minimal ONNX model: input (1,3,H,W) -> GlobalAveragePool -> Flatten -> (1,3)."""

    def _tensor_type(dims: list[int]) -> bytes:
        shape = b"".join(_pb_bytes(1, _pb_int(1, d)) for d in dims)
        tensor = _pb_int(1, 1) + _pb_bytes(2, shape)  # elem_type=1 (FLOAT)
        return _pb_bytes(1, tensor)

    def _value_info(name: str, dims: list[int]) -> bytes:
        return _pb_str(1, name) + _pb_bytes(2, _tensor_type(dims))

    node_gap = _pb_str(1, "input") + _pb_str(2, "gap_out") + _pb_str(4, "GlobalAveragePool")
    node_flat = _pb_str(1, "gap_out") + _pb_str(2, "embedding") + _pb_str(4, "Flatten")

    graph = (
        _pb_bytes(1, node_gap)
        + _pb_bytes(1, node_flat)
        + _pb_str(2, "tiny_embed")
        + _pb_bytes(11, _value_info("input", [1, 3, size, size]))
        + _pb_bytes(12, _value_info("embedding", [1, 3]))
    )
    opset = _pb_str(1, "") + _pb_int(2, 13)
    model = _pb_int(1, 7) + _pb_bytes(7, graph) + _pb_bytes(8, opset)
    path.write_bytes(model)


def _write_minimal_nhwc_onnx(path: Path, size: int = 16) -> None:
    """Write a valid minimal NHWC ONNX model: (1,H,W,3) -> Transpose(0,3,1,2) -> GAP -> Flatten -> (1,3)."""

    def _tensor_type(dims: list[int]) -> bytes:
        shape = b"".join(_pb_bytes(1, _pb_int(1, d)) for d in dims)
        tensor = _pb_int(1, 1) + _pb_bytes(2, shape)
        return _pb_bytes(1, tensor)

    def _value_info(name: str, dims: list[int]) -> bytes:
        return _pb_str(1, name) + _pb_bytes(2, _tensor_type(dims))

    # AttributeProto: name="perm" (field 1), ints=[0,3,1,2] (field 7 repeated), type=INTS=7 (field 20)
    attr_perm = (
        _pb_str(1, "perm")
        + _pb_int(8, 0)
        + _pb_int(8, 3)
        + _pb_int(8, 1)
        + _pb_int(8, 2)
        + _pb_int(20, 7)
    )
    node_tr = (
        _pb_str(1, "input")
        + _pb_str(2, "nchw_out")
        + _pb_str(4, "Transpose")
        + _pb_bytes(5, attr_perm)
    )
    node_gap = _pb_str(1, "nchw_out") + _pb_str(2, "gap_out") + _pb_str(4, "GlobalAveragePool")
    node_flat = _pb_str(1, "gap_out") + _pb_str(2, "embedding") + _pb_str(4, "Flatten")

    graph = (
        _pb_bytes(1, node_tr)
        + _pb_bytes(1, node_gap)
        + _pb_bytes(1, node_flat)
        + _pb_str(2, "tiny_nhwc_embed")
        + _pb_bytes(11, _value_info("input", [1, size, size, 3]))
        + _pb_bytes(12, _value_info("embedding", [1, 3]))
    )
    opset = _pb_str(1, "") + _pb_int(2, 13)
    model = _pb_int(1, 7) + _pb_bytes(7, graph) + _pb_bytes(8, opset)
    path.write_bytes(model)

def _make_textured_rgb(w: int = 160, h: int = 160, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    r = 120 + 45 * np.sin(xx / 8.0) + 20 * np.cos(yy / 10.0)
    g = 110 + 40 * np.cos((xx + yy) / 11.0)
    b = 130 + 35 * np.sin((xx - yy) / 9.0)
    arr = np.stack([r, g, b], axis=-1) + rng.normal(0, 10.0, size=(h, w, 3))
    return np.clip(arr, 15, 240).astype(np.uint8)


class TestRunnerAndL2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_13_onnx_gate_missing_model_fail_closed_vs_optional(self):
        arr = _make_textured_rgb(64, 64)
        img = LoadedImage(Path("a.png"), arr, 64, 64, False, "PNG")

        req_cfg = ONNXEmbeddingConfig(
            enabled=True, required=True, model_path=str(self.root / "missing.onnx"), min_cosine=0.8
        )
        res_req = ONNXEmbeddingGate(req_cfg).evaluate(img, img)
        self.assertEqual(res_req.status, "REJECT")
        self.assertEqual(res_req.reason_code, "MODEL_UNAVAILABLE")

        opt_cfg = ONNXEmbeddingConfig(
            enabled=True, required=False, model_path=str(self.root / "missing.onnx"), min_cosine=0.8
        )
        res_opt = ONNXEmbeddingGate(opt_cfg).evaluate(img, img)
        self.assertEqual(res_opt.status, "REVIEW")
        self.assertEqual(res_opt.reason_code, "MODEL_UNAVAILABLE")

    def test_14_onnx_gate_real_onnxruntime_inference(self):
        if not HAS_ORT:
            self.skipTest("onnxruntime not installed")
        model_path = self.root / "tiny_gap.onnx"
        _write_minimal_gap_onnx(model_path, size=16)

        cfg = ONNXEmbeddingConfig(
            enabled=True,
            required=True,
            model_path=str(model_path),
            input_size=16,
            min_cosine=0.90,
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
        )
        gate = ONNXEmbeddingGate(cfg)

        ref_arr = np.full((64, 64, 3), [220, 40, 30], dtype=np.uint8)
        same_arr = np.full((64, 64, 3), [215, 42, 32], dtype=np.uint8)
        diff_arr = np.full((64, 64, 3), [25, 40, 230], dtype=np.uint8)

        ref_img = LoadedImage(Path("ref.png"), ref_arr, 64, 64, False, "PNG")
        same_img = LoadedImage(Path("same.png"), same_arr, 64, 64, False, "PNG")
        diff_img = LoadedImage(Path("diff.png"), diff_arr, 64, 64, False, "PNG")

        res_pass = gate.evaluate(same_img, ref_img)
        self.assertEqual(res_pass.status, "PASS")
        self.assertGreater(res_pass.metrics["cosine_similarity"], 0.99)

        res_reject = gate.evaluate(diff_img, ref_img)
        self.assertEqual(res_reject.status, "REJECT")
        self.assertEqual(res_reject.reason_code, "EMBEDDING_DRIFT")
        self.assertLess(res_reject.metrics["cosine_similarity"], 0.50)

    def test_15_batch_runner_mixed_pass_reject_corrupt_isolation(self):
        in_dir = self.root / "in"
        out_dir = self.root / "out"
        in_dir.mkdir()

        ref_arr = _make_textured_rgb(160, 160, seed=5)
        ref_path = self.root / "ref.png"
        Image.fromarray(ref_arr).save(ref_path)

        # Circular editable mask
        yy, xx = np.ogrid[:160, :160]
        mask = (xx - 80) ** 2 + (yy - 80) ** 2 <= 25 ** 2
        mask_arr = np.zeros((160, 160, 4), dtype=np.uint8)
        mask_arr[mask, 3] = 255
        mask_path = self.root / "mask.png"
        Image.fromarray(mask_arr, mode="RGBA").save(mask_path)

        # 3 clean pass images (edits strictly inside mask)
        for i in range(3):
            c = ref_arr.copy()
            c[mask] = np.clip(c[mask].astype(np.int16) + 10 * (i + 1), 0, 255).astype(np.uint8)
            Image.fromarray(c).save(in_dir / f"good_{i}.png")

        # 1 blurry reject
        blur_img = Image.fromarray(ref_arr).filter(ImageFilter.GaussianBlur(radius=6.0))
        blur_img.save(in_dir / "bad_blur.png")

        # 1 mask-leak reject
        leak = ref_arr.copy()
        leak[2, 2] = (leak[2, 2].astype(np.int16) + 80) % 255
        Image.fromarray(leak).save(in_dir / "bad_leak.png")

        # 1 corrupted zero-byte file
        (in_dir / "bad_corrupt.jpg").write_bytes(b"")

        policy = PolicyConfig(
            name="batch_test",
            mask_semantics="editable_region",
            resolution=ResolutionGateConfig(enabled=True, min_width=128, min_height=128),
            blur=BlurGateConfig(enabled=True, min_laplacian_var=50.0),
            clipping=ClippingGateConfig(enabled=True, max_highlight_pct=10.0, max_shadow_pct=10.0),
            mask_lock=MaskLockGateConfig(enabled=True, max_outside_diff_pct=0.0, pixel_tolerance=1),
            windowed_ssim=WindowedSSIMConfig(enabled=False),
            onnx_embedding=ONNXEmbeddingConfig(enabled=False),
        )

        summary = run_batch_qa(
            input_path=in_dir,
            output_dir=out_dir,
            policy=policy,
            reference_path=ref_path,
            mask_path=mask_path,
            route_mode="copy",
        )

        self.assertEqual(summary.total, 6)
        self.assertEqual(summary.passed, 3)
        self.assertEqual(summary.rejected, 3)
        self.assertEqual(len(list((out_dir / "pass").iterdir())), 3)
        self.assertEqual(len(list((out_dir / "reject").iterdir())), 3)

        report = json.loads((out_dir / "qa_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["passed"], 3)
        self.assertEqual(report["summary"]["rejected"], 3)

        manifest_lines = [
            json.loads(line)
            for line in (out_dir / "reroll_manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(manifest_lines), 3)
        reasons_by_file = {item["file"]: item["reason_codes"] for item in manifest_lines}
        self.assertIn("DECODE_ERROR", reasons_by_file["bad_corrupt.jpg"])
        self.assertIn("MASK_LEAK", reasons_by_file["bad_leak.png"])
        self.assertIn("BLUR_TOO_LOW", reasons_by_file["bad_blur.png"])

    def test_16_cli_exit_codes_0_2_1(self):
        clean_dir = self.root / "clean"
        clean_dir.mkdir()
        Image.fromarray(_make_textured_rgb(256, 256)).save(clean_dir / "ok.png")

        policy_path = self.root / "p.yaml"
        policy_path.write_text(
            """
name: cli_test
gates:
  resolution:
    enabled: true
    min_width: 200
    min_height: 200
  blur:
    enabled: true
    min_laplacian_var: 40.0
""",
            encoding="utf-8",
        )

        # Clean batch -> exit 0
        rc0 = cli_main(
            [
                "audit",
                "--input",
                str(clean_dir),
                "--policy",
                str(policy_path),
                "--out",
                str(self.root / "out0"),
            ]
        )
        self.assertEqual(rc0, 0)

        # Add a tiny image -> exit 2
        Image.fromarray(_make_textured_rgb(64, 64)).save(clean_dir / "too_small.png")
        rc2 = cli_main(
            [
                "audit",
                "--input",
                str(clean_dir),
                "--policy",
                str(policy_path),
                "--out",
                str(self.root / "out2"),
            ]
        )
        self.assertEqual(rc2, 2)

        # Missing policy -> exit 1
        rc1 = cli_main(
            [
                "audit",
                "--input",
                str(clean_dir),
                "--policy",
                str(self.root / "does_not_exist.yaml"),
                "--out",
                str(self.root / "out1"),
            ]
        )
        self.assertEqual(rc1, 1)

    def test_17_cli_single_file_audit(self):
        img_path = self.root / "single.png"
        Image.fromarray(_make_textured_rgb(256, 256)).save(img_path)
        policy_path = self.root / "p.yaml"
        policy_path.write_text("name: single_test\ngates:\n  resolution:\n    min_width: 128\n    min_height: 128\n", encoding="utf-8")
        rc = cli_main(
            [
                "audit",
                "--input",
                str(img_path),
                "--policy",
                str(policy_path),
                "--out",
                str(self.root / "out_single"),
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue((self.root / "out_single" / "pass" / "single.png").is_file())

    def test_18_batch_heic_supported(self):
        if not HAS_HEIF:
            self.skipTest("pillow-heif not installed")
        in_dir = self.root / "heic_in"
        in_dir.mkdir()
        Image.fromarray(_make_textured_rgb(256, 256)).save(in_dir / "iphone_shot.heic", format="HEIF")
        policy = PolicyConfig(
            name="heic_batch",
            resolution=ResolutionGateConfig(enabled=True, min_width=128, min_height=128),
            blur=BlurGateConfig(enabled=True, min_laplacian_var=30.0),
            clipping=ClippingGateConfig(enabled=True),
        )
        summary = run_batch_qa(in_dir, self.root / "heic_out", policy)
        self.assertEqual(summary.total, 1)
        self.assertEqual(summary.passed, 1)

    def test_19_determinism_identical_runs(self):
        in_dir = self.root / "det_in"
        in_dir.mkdir()
        Image.fromarray(_make_textured_rgb(160, 160, seed=1)).save(in_dir / "a.png")
        Image.fromarray(_make_textured_rgb(64, 64, seed=2)).save(in_dir / "b.png")
        policy = PolicyConfig(
            name="det",
            resolution=ResolutionGateConfig(enabled=True, min_width=128, min_height=128),
            blur=BlurGateConfig(enabled=True, min_laplacian_var=40.0),
        )
        run_batch_qa(in_dir, self.root / "det_1", policy)
        run_batch_qa(in_dir, self.root / "det_2", policy)
        m1 = (self.root / "det_1" / "reroll_manifest.jsonl").read_text(encoding="utf-8")
        m2 = (self.root / "det_2" / "reroll_manifest.jsonl").read_text(encoding="utf-8")
        self.assertEqual(m1, m2)

    def test_20_windowed_ssim_respects_editable_mask(self):
        ref_arr = _make_textured_rgb(256, 256, seed=13)
        mask = np.zeros((256, 256), dtype=np.bool_)
        mask[64:128, 64:128] = True

        edited = ref_arr.copy()
        rng = np.random.default_rng(77)
        edited[64:128, 64:128] = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)

        cfg = WindowedSSIMConfig(enabled=True, window_size=64, min_mean_ssim=0.95, min_window_ssim=0.95)
        res = check_windowed_ssim(
            LoadedImage(Path("e.png"), edited, 256, 256, False, "PNG"),
            LoadedImage(Path("r.png"), ref_arr, 256, 256, False, "PNG"),
            cfg,
            mask=mask,
        )
        self.assertEqual(res.status, "PASS")
        self.assertAlmostEqual(res.metrics["min_window_ssim"], 1.0, places=4)


    def test_22_onnx_gate_auto_detects_nhwc_layout(self):
        if not HAS_ORT:
            self.skipTest("onnxruntime not installed")
        model_path = self.root / "tiny_nhwc.onnx"
        _write_minimal_nhwc_onnx(model_path, size=16)

        cfg = ONNXEmbeddingConfig(
            enabled=True,
            required=True,
            model_path=str(model_path),
            input_size=16,
            input_layout="auto",
            min_cosine=0.90,
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
        )
        gate = ONNXEmbeddingGate(cfg)

        ref_arr = np.full((64, 64, 3), [210, 50, 40], dtype=np.uint8)
        same_arr = np.full((64, 64, 3), [205, 52, 42], dtype=np.uint8)
        diff_arr = np.full((64, 64, 3), [30, 50, 225], dtype=np.uint8)

        ref_img = LoadedImage(Path("ref.png"), ref_arr, 64, 64, False, "PNG")
        res_pass = gate.evaluate(LoadedImage(Path("s.png"), same_arr, 64, 64, False, "PNG"), ref_img)
        self.assertEqual(res_pass.status, "PASS")
        self.assertEqual(res_pass.metrics["detected_layout"], "nhwc")

        res_rej = gate.evaluate(LoadedImage(Path("d.png"), diff_arr, 64, 64, False, "PNG"), ref_img)
        self.assertEqual(res_rej.status, "REJECT")
        self.assertEqual(res_rej.reason_code, "EMBEDDING_DRIFT")

    def test_24_batch_indices_sync_with_corrupt_file(self):
        in_dir = self.root / "idx_in"
        out_dir = self.root / "idx_out"
        in_dir.mkdir()
        # Sorted order: 0=00_ok.png, 1=01_corrupt.jpg, 2=02_small.png, 3=03_ok.png
        Image.fromarray(_make_textured_rgb(200, 200, seed=1)).save(in_dir / "00_ok.png")
        (in_dir / "01_corrupt.jpg").write_bytes(b"")
        Image.fromarray(_make_textured_rgb(64, 64, seed=2)).save(in_dir / "02_small.png")
        Image.fromarray(_make_textured_rgb(200, 200, seed=3)).save(in_dir / "03_ok.png")

        policy = PolicyConfig(
            name="idx_sync",
            resolution=ResolutionGateConfig(enabled=True, min_width=128, min_height=128),
            blur=BlurGateConfig(enabled=True, min_laplacian_var=30.0),
        )
        summary = run_batch_qa(in_dir, out_dir, policy)
        self.assertEqual(summary.passed_indices, [0, 3])
        self.assertEqual(summary.rejected_indices, [1, 2])

        report = json.loads(summary.report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["passed_indices"], [0, 3])
        self.assertEqual(report["summary"]["rejected_indices"], [1, 2])
        self.assertEqual([r["batch_index"] for r in report["results"]], [0, 1, 2, 3])

        manifest = [
            json.loads(line)
            for line in summary.manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual([m["batch_index"] for m in manifest], [1, 2])

    def test_25_ecommerce_preset_catches_white_fringe_end_to_end(self):
        from imageseal.cli import _load_policy_from_arg
        policy = _load_policy_from_arg("ecommerce_bg_swap")

        in_dir = self.root / "ecomm_in"
        out_dir = self.root / "ecomm_out"
        in_dir.mkdir()

        h, w = 512, 512
        yy, xx = np.ogrid[:h, :w]
        sku = (xx - 256) ** 2 + (yy - 256) ** 2 <= 90 ** 2
        editable = ~sku

        ref = _make_textured_rgb(w, h, seed=21)
        ref[sku] = np.clip(ref[sku].astype(np.int16) - 60, 20, 100).astype(np.uint8)
        ref_path = self.root / "ref.png"
        Image.fromarray(ref).save(ref_path)

        mask_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        mask_rgba[sku, 3] = 255
        mask_path = self.root / "mask.png"
        Image.fromarray(mask_rgba, mode="RGBA").save(mask_path)

        # Candidate with dark background + 2px pure-white fringe halo around SKU
        cand = ref.copy()
        dark_bg = _make_textured_rgb(w, h, seed=99)
        dark_bg = np.clip(dark_bg.astype(np.int16) - 60, 20, 110).astype(np.uint8)
        cand[editable] = dark_bg[editable]
        halo = ((xx - 256) ** 2 + (yy - 256) ** 2 <= 92 ** 2) & editable
        cand[halo] = [252, 252, 252]
        Image.fromarray(cand).save(in_dir / "fringe_bad.png")

        summary = run_batch_qa(in_dir, out_dir, policy, reference_path=ref_path, mask_path=mask_path)
        self.assertEqual(summary.rejected, 1)
        manifest = json.loads(summary.manifest_path.read_text(encoding="utf-8").strip())
        self.assertIn("EDGE_WHITE_FRINGE", manifest["reason_codes"])

if __name__ == "__main__":
    unittest.main()
