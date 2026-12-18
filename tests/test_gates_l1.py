import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from imageseal.gates_l1 import (
    check_edge_fringe,
    check_exposure_clipping,
    check_mask_lock,
    check_resolution_and_aspect,
    check_sharpness_blur,
    check_windowed_ssim,
)
from imageseal.io import LoadedImage
from imageseal.policy import (
    BlurGateConfig,
    ClippingGateConfig,
    EdgeFringeGateConfig,
    MaskLockGateConfig,
    ResolutionGateConfig,
    WindowedSSIMConfig,
)


def _make_loaded(arr: np.ndarray, name: str = "img.png") -> LoadedImage:
    h, w = arr.shape[:2]
    return LoadedImage(
        path=Path(name),
        rgb=arr.astype(np.uint8),
        width=w,
        height=h,
        icc_converted=False,
        fmt="PNG",
    )


def _make_textured_rgb(w: int = 256, h: int = 256, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base_r = 110 + 45 * np.sin(xx / 9.0) + 25 * np.cos(yy / 11.0)
    base_g = 115 + 40 * np.cos((xx + yy) / 13.0)
    base_b = 120 + 35 * np.sin((xx - yy) / 10.0)
    noise = rng.normal(0, 12.0, size=(h, w, 3))
    arr = np.stack([base_r, base_g, base_b], axis=-1) + noise
    return np.clip(arr, 15, 240).astype(np.uint8)


class TestGatesL1(unittest.TestCase):
    def test_08_resolution_and_aspect_gate(self):
        cfg = ResolutionGateConfig(
            enabled=True, min_width=256, min_height=256, aspect_ratio="4:3", aspect_tolerance=0.05
        )
        ok_img = _make_loaded(np.full((300, 400, 3), 128, dtype=np.uint8))
        res = check_resolution_and_aspect(ok_img, cfg)
        self.assertEqual(res.status, "PASS")

        small_img = _make_loaded(np.full((150, 200, 3), 128, dtype=np.uint8))
        res_small = check_resolution_and_aspect(small_img, cfg)
        self.assertEqual(res_small.status, "REJECT")
        self.assertEqual(res_small.reason_code, "RESOLUTION_TOO_LOW")

        bad_aspect = _make_loaded(np.full((300, 600, 3), 128, dtype=np.uint8))
        res_aspect = check_resolution_and_aspect(bad_aspect, cfg)
        self.assertEqual(res_aspect.status, "REJECT")
        self.assertEqual(res_aspect.reason_code, "ASPECT_RATIO_MISMATCH")

    def test_09_blur_sharpness_gate(self):
        cfg = BlurGateConfig(enabled=True, min_laplacian_var=60.0)
        sharp_arr = _make_textured_rgb(256, 256)
        sharp_res = check_sharpness_blur(_make_loaded(sharp_arr), cfg)
        self.assertEqual(sharp_res.status, "PASS")
        self.assertGreater(sharp_res.metrics["laplacian_var"], 60.0)

        blurred_pil = Image.fromarray(sharp_arr).filter(ImageFilter.GaussianBlur(radius=6.0))
        blur_res = check_sharpness_blur(_make_loaded(np.asarray(blurred_pil)), cfg)
        self.assertEqual(blur_res.status, "REJECT")
        self.assertEqual(blur_res.reason_code, "BLUR_TOO_LOW")

    def test_10_exposure_clipping_gate(self):
        cfg = ClippingGateConfig(enabled=True, max_highlight_pct=5.0, max_shadow_pct=10.0)
        normal = _make_loaded(_make_textured_rgb(128, 128))
        self.assertEqual(check_exposure_clipping(normal, cfg).status, "PASS")

        blown = _make_textured_rgb(128, 128)
        blown[:40, :, :] = 255  # >31% blown
        res_hi = check_exposure_clipping(_make_loaded(blown), cfg)
        self.assertEqual(res_hi.status, "REJECT")
        self.assertEqual(res_hi.reason_code, "HIGHLIGHT_CLIP")

        crushed = _make_textured_rgb(128, 128)
        crushed[:40, :, :] = 0  # >31% crushed
        res_lo = check_exposure_clipping(_make_loaded(crushed), cfg)
        self.assertEqual(res_lo.status, "REJECT")
        self.assertEqual(res_lo.reason_code, "SHADOW_CRUSH")

    def test_11_arbitrary_alpha_mask_lock_gate(self):
        cfg = MaskLockGateConfig(enabled=True, max_outside_diff_pct=0.0, pixel_tolerance=1)
        ref_arr = _make_textured_rgb(160, 160)
        yy, xx = np.ogrid[:160, :160]
        # Non-rectangular circular editable mask
        mask = (xx - 80) ** 2 + (yy - 80) ** 2 <= 30 ** 2

        # Case A: Edit strictly inside circular mask -> PASS with 0.0% outside drift
        cand_ok = ref_arr.copy()
        cand_ok[mask] = np.clip(cand_ok[mask].astype(np.int16) + 40, 0, 255).astype(np.uint8)
        res_ok = check_mask_lock(_make_loaded(cand_ok), _make_loaded(ref_arr), mask, cfg)
        self.assertEqual(res_ok.status, "PASS")
        self.assertEqual(res_ok.metrics["outside_diff_pixels"], 0)

        # Case B: Single pixel leak outside mask -> REJECT with MASK_LEAK
        cand_leak = cand_ok.copy()
        cand_leak[5, 5] = (cand_leak[5, 5].astype(np.int16) + 25) % 255
        res_leak = check_mask_lock(_make_loaded(cand_leak), _make_loaded(ref_arr), mask, cfg)
        self.assertEqual(res_leak.status, "REJECT")
        self.assertEqual(res_leak.reason_code, "MASK_LEAK")
        self.assertEqual(res_leak.metrics["outside_diff_pixels"], 1)

        # Case C: Size mismatch fails closed -> SIZE_MISMATCH
        wrong_size = _make_loaded(_make_textured_rgb(120, 120))
        res_sz = check_mask_lock(wrong_size, _make_loaded(ref_arr), mask, cfg)
        self.assertEqual(res_sz.status, "REJECT")
        self.assertEqual(res_sz.reason_code, "SIZE_MISMATCH")

    def test_12_windowed_ssim_catches_localized_distortion(self):
        cfg = WindowedSSIMConfig(
            enabled=True, window_size=64, min_mean_ssim=0.80, min_window_ssim=0.70
        )
        ref_arr = _make_textured_rgb(256, 256, seed=7)
        # Identical passes cleanly
        res_id = check_windowed_ssim(_make_loaded(ref_arr), _make_loaded(ref_arr), cfg)
        self.assertEqual(res_id.status, "PASS")
        self.assertAlmostEqual(res_id.metrics["min_window_ssim"], 1.0, places=4)

        # Corrupt a single 64x64 localized patch (~6.25% of total image area)
        corrupted = ref_arr.copy()
        rng = np.random.default_rng(999)
        corrupted[64:128, 64:128] = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        res_loc = check_windowed_ssim(_make_loaded(corrupted), _make_loaded(ref_arr), cfg)
        # Mean SSIM stays high (>0.90), proving global SSIM would miss it,
        # while min_window_ssim catches the localized corruption!
        self.assertGreater(res_loc.metrics["mean_ssim"], 0.85)
        self.assertLess(res_loc.metrics["min_window_ssim"], 0.30)
        self.assertEqual(res_loc.status, "REJECT")
        self.assertEqual(res_loc.reason_code, "LOCAL_STRUCTURE_DRIFT")


    def test_23_edge_fringe_catches_white_halo_and_ignores_clean_and_white_bg(self):
        cfg = EdgeFringeGateConfig(
            enabled=True, ring_width=2, max_fringe_pct=12.0, luma_spike_threshold=35.0
        )
        h, w = 160, 160
        yy, xx = np.ogrid[:h, :w]
        sku = (xx - 80) ** 2 + (yy - 80) ** 2 <= 36 ** 2
        editable_bg = ~sku

        # Case A: Clean cutout on dark studio background -> PASS
        clean = np.full((h, w, 3), [55, 60, 70], dtype=np.uint8)
        clean[sku] = [40, 70, 95]
        res_clean = check_edge_fringe(_make_loaded(clean), editable_bg, cfg)
        self.assertEqual(res_clean.status, "PASS")

        # Case B: 2px pure-white cutout fringe halo around SKU -> REJECT (EDGE_WHITE_FRINGE)
        fringe = clean.copy()
        halo_ring = ((xx - 80) ** 2 + (yy - 80) ** 2 <= 38 ** 2) & editable_bg
        fringe[halo_ring] = [250, 250, 250]
        res_fringe = check_edge_fringe(_make_loaded(fringe), editable_bg, cfg)
        self.assertEqual(res_fringe.status, "REJECT")
        self.assertEqual(res_fringe.reason_code, "EDGE_WHITE_FRINGE")
        self.assertGreater(res_fringe.metrics["fringe_pct"], 50.0)

        # Case C: Legitimate pure-white studio backdrop -> PASS (false-positive guard)
        white_bg = np.full((h, w, 3), [248, 248, 248], dtype=np.uint8)
        white_bg[sku] = [40, 70, 95]
        res_white = check_edge_fringe(_make_loaded(white_bg), editable_bg, cfg)
        self.assertEqual(res_white.status, "PASS")

if __name__ == "__main__":
    unittest.main()
