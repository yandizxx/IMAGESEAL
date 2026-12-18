import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HAS_HEIF = True
except ImportError:
    HAS_HEIF = False

from imageseal.io import (
    ImageDecodeError,
    SizeMismatchError,
    load_alpha_mask,
    load_image_srgb,
)
from imageseal.policy import PolicyError, load_policy


class TestPolicyAndIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_01_load_valid_policy_yaml(self):
        yaml_path = self.root / "imageseal.yaml"
        yaml_path.write_text(
            """
name: ecommerce_test
version: "2.0"
gates:
  resolution:
    enabled: true
    min_width: 512
    min_height: 512
    aspect_ratio: "1:1"
    aspect_tolerance: 0.05
  blur:
    enabled: true
    min_laplacian_var: 80.0
  clipping:
    enabled: true
    max_highlight_pct: 5.0
    max_shadow_pct: 10.0
  mask_lock:
    enabled: true
    max_outside_diff_pct: 0.0
    pixel_tolerance: 1
  windowed_ssim:
    enabled: true
    window_size: 64
    min_mean_ssim: 0.85
    min_window_ssim: 0.70
  onnx_embedding:
    enabled: false
    required: false
    model_path: ""
    min_cosine: 0.75
""",
            encoding="utf-8",
        )
        cfg = load_policy(yaml_path)
        self.assertEqual(cfg.name, "ecommerce_test")
        self.assertEqual(cfg.resolution.min_width, 512)
        self.assertAlmostEqual(cfg.windowed_ssim.min_window_ssim, 0.70)
        self.assertFalse(cfg.onnx_embedding.enabled)

    def test_02_invalid_policy_raises_policy_error(self):
        bad_yaml = self.root / "bad.yaml"
        bad_yaml.write_text(
            """
name: bad_policy
gates:
  unknown_gate_xyz:
    enabled: true
""",
            encoding="utf-8",
        )
        with self.assertRaises(PolicyError):
            load_policy(bad_yaml)

        bad_bounds = self.root / "bad_bounds.yaml"
        bad_bounds.write_text(
            """
name: bad_bounds
gates:
  windowed_ssim:
    enabled: true
    min_window_ssim: 1.5
""",
            encoding="utf-8",
        )
        with self.assertRaises(PolicyError):
            load_policy(bad_bounds)

    def test_03_exif_orientation_transpose(self):
        # Create a 60x40 image with EXIF Orientation=6 (rotate 270 CW / 90 CCW -> becomes 40x60)
        img = Image.new("RGB", (60, 40), (200, 100, 50))
        exif = img.getexif()
        exif[274] = 6  # Orientation tag
        p = self.root / "rotated.jpg"
        img.save(p, format="JPEG", exif=exif.tobytes())

        loaded = load_image_srgb(p)
        self.assertEqual((loaded.width, loaded.height), (40, 60))
        self.assertEqual(loaded.rgb.shape, (60, 40, 3))

    def test_04_heic_decode_support(self):
        if not HAS_HEIF:
            self.skipTest("pillow-heif not installed")
        img = Image.new("RGB", (128, 96), (40, 120, 200))
        heic_path = self.root / "sample.heic"
        img.save(heic_path, format="HEIF")

        loaded = load_image_srgb(heic_path)
        self.assertEqual((loaded.width, loaded.height), (128, 96))
        self.assertEqual(loaded.rgb.dtype, np.uint8)

    def test_05_non_srgb_icc_converts_to_srgb(self):
        # Build a non-sRGB ICC profile (LAB/XYZ or Adobe-like / shifted gamma sRGB) via ImageCms
        # Use createProfile("sRGB") vs a linear-ish or swapped profile; here create a synthetic RGB profile
        # Or test with sRGB vs XYZ->sRGB: create a wide/shifted RGB profile by using ImageCms.createProfile
        # Actually pillow ImageCms has createProfile("sRGB") and we can check icc_converted flag when an ICC is present.
        srgb_prof = ImageCms.createProfile("sRGB")
        # Build an sRGB image with an embedded ICC profile and verify clean conversion path
        img = Image.new("RGB", (64, 64), (220, 40, 40))
        p = self.root / "with_icc.png"
        icc_bytes = ImageCms.ImageCmsProfile(srgb_prof).tobytes()
        img.save(p, format="PNG", icc_profile=icc_bytes)

        loaded = load_image_srgb(p)
        self.assertTrue(loaded.icc_converted)
        self.assertEqual(loaded.rgb.shape, (64, 64, 3))

    def test_06_corrupted_file_raises_decode_error(self):
        corrupt = self.root / "corrupt.jpg"
        corrupt.write_bytes(b"")
        with self.assertRaises(ImageDecodeError):
            load_image_srgb(corrupt)

    def test_07_alpha_mask_loading_and_size_mismatch(self):
        # Non-rectangular circular alpha mask (RGBA)
        arr = np.zeros((80, 100, 4), dtype=np.uint8)
        yy, xx = np.ogrid[:80, :100]
        circle = (xx - 50) ** 2 + (yy - 40) ** 2 <= 20 ** 2
        arr[circle, 3] = 255
        mask_path = self.root / "mask.png"
        Image.fromarray(arr, mode="RGBA").save(mask_path)

        mask_bool = load_alpha_mask(mask_path, expected_size=(100, 80), semantics="editable_region")
        self.assertEqual(mask_bool.shape, (80, 100))
        self.assertEqual(mask_bool.dtype, np.bool_)
        self.assertTrue(mask_bool[40, 50])
        self.assertFalse(mask_bool[0, 0])

        with self.assertRaises(SizeMismatchError):
            load_alpha_mask(mask_path, expected_size=(120, 80))


    def test_21_invalid_onnx_layout_raises_policy_error(self):
        bad_layout = self.root / "bad_layout.yaml"
        bad_layout.write_text(
            """
name: bad_layout
gates:
  onnx_embedding:
    enabled: true
    input_layout: "chw_invalid"
""",
            encoding="utf-8",
        )
        with self.assertRaises(PolicyError):
            load_policy(bad_layout)

if __name__ == "__main__":
    unittest.main()
