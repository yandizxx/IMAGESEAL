"""L1 deterministic physical, T2I hygiene (flat/border/collage/dHash), Alpha Mask, edge-fringe, and SSIM gates."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from PIL import Image

from imageseal.io import LoadedImage
from imageseal.policy import (
    BlockinessGateConfig,
    BlurGateConfig,
    BorderCollageGateConfig,
    ClippingGateConfig,
    ColorCastGateConfig,
    EdgeFringeGateConfig,
    FlatFrameGateConfig,
    MaskLockGateConfig,
    NoiseGateConfig,
    ResolutionGateConfig,
    SpectralGridGateConfig,
    TransparentBgGateConfig,
    WindowedSSIMConfig,
)


@dataclass(frozen=True)
class GateResult:
    gate: str
    status: Literal["PASS", "REVIEW", "REJECT", "SKIPPED"]
    reason_code: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    score: float | None = None
    confidence: float | None = None
    hard_gate: bool = True
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "gate": self.gate,
            "status": self.status,
            "reason_code": self.reason_code,
            "metrics": dict(self.metrics),
            "message": self.message,
            "hard_gate": self.hard_gate,
        }
        if self.score is not None:
            d["score"] = self.score
        if self.confidence is not None:
            d["confidence"] = self.confidence
        if self.remediation:
            d["remediation"] = self.remediation
        return d


def _rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (H, W, 3) to float32 BT.709 luminance in [0, 255]."""
    arr = rgb.astype(np.float32)
    return 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]


def _box_sum_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """O(1)-passes 2D (2*radius+1)x(2*radius+1) box sum via float64/int64 integral images."""
    acc_dtype = np.float64 if np.issubdtype(arr.dtype, np.floating) else np.int64
    arr_acc = np.asarray(arr, dtype=acc_dtype)
    if radius <= 0:
        return arr_acc.copy()
    padded = np.pad(arr_acc, ((radius + 1, radius), (radius + 1, radius)), mode="constant")
    cs = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    h, w = arr_acc.shape
    k = 2 * radius + 1
    return cs[k : k + h, k : k + w] - cs[0:h, k : k + w] - cs[k : k + h, 0:w] + cs[0:h, 0:w]


def _binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """O(1)-passes Chebyshev binary dilation of `radius` using 2D integral image box sum."""
    if radius <= 0:
        return mask.astype(np.bool_, copy=True)
    return _box_sum_2d(mask.astype(np.int32), radius) > 0


def _binary_erode(mask: np.ndarray, radius: int) -> np.ndarray:
    """O(1)-passes square structuring-element binary erosion with zero-padded boundary."""
    m_bool = mask.astype(np.bool_, copy=False)
    if radius <= 0:
        return m_bool.copy()
    if m_bool.shape[0] <= 2 * radius or m_bool.shape[1] <= 2 * radius:
        return np.zeros_like(m_bool, dtype=bool)
    win_area = (2 * radius + 1) ** 2
    return _box_sum_2d(m_bool.astype(np.int64), radius) == win_area


def _check_mask_shape(
    gate: str, img: LoadedImage, mask: np.ndarray | None, *, scope: str | None = None, ref_label: str = "candidate"
) -> GateResult | None:
    extra = {"scope": scope} if scope else {}
    if mask is None:
        return GateResult(
            gate=gate, status="REJECT", reason_code="MASK_MISSING", metrics=extra,
            message=f"{gate}.scope is '{scope}' but no mask was provided" if scope else f"No mask provided for {gate}",
        )
    if mask.ndim != 2:
        return GateResult(
            gate=gate, status="REJECT", reason_code="INVALID_MASK",
            metrics={"mask_shape": str(mask.shape), f"{ref_label}_size": f"{img.width}x{img.height}", **extra},
            message=f"Expected 2D mask for {gate}, got shape {mask.shape}",
        )
    if mask.shape != (img.height, img.width):
        return GateResult(
            gate=gate, status="REJECT", reason_code="SIZE_MISMATCH",
            metrics={"mask_size": f"{mask.shape[1]}x{mask.shape[0]}", f"{ref_label}_size": f"{img.width}x{img.height}", **extra},
            message=f"Mask dimensions differ from {ref_label} for {gate}",
        )
    return None


def _check_pair_dims(gate: str, candidate: LoadedImage, reference: LoadedImage) -> GateResult | None:
    if (candidate.width, candidate.height) != (reference.width, reference.height):
        return GateResult(
            gate=gate, status="REJECT", reason_code="SIZE_MISMATCH",
            metrics={"candidate_size": f"{candidate.width}x{candidate.height}", "reference_size": f"{reference.width}x{reference.height}"},
            message=f"Candidate dimensions differ from reference for {gate}; refusing silent resize",
        )
    return None


def _masked_box_mean(
    values: np.ndarray, valid: np.ndarray, radius: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute local (2*radius+1)x(2*radius+1) box mean over `valid` pixels via 2D float32 integral images."""
    v = np.where(valid, values.astype(np.float32, copy=False), np.float32(0.0))
    c = valid.astype(np.float32)
    sum_v = _box_sum_2d(v, radius)
    sum_c = _box_sum_2d(c, radius)
    mean = np.where(sum_c > 0.5, sum_v / np.maximum(sum_c, np.float32(1.0)), np.float32(0.0))
    return mean, sum_c


def _mask_bbox(mask_2d: np.ndarray, pad: int) -> tuple[int, int, int, int]:
    """Compute padded bounding box (y0, y1, x0, x1) of True pixels in a 2D boolean mask."""
    h, w = mask_2d.shape
    rows = np.flatnonzero(np.any(mask_2d, axis=1))
    cols = np.flatnonzero(np.any(mask_2d, axis=0))
    if rows.size == 0 or cols.size == 0:
        return 0, h, 0, w
    y0 = max(0, int(rows[0]) - pad)
    y1 = min(h, int(rows[-1]) + 1 + pad)
    x0 = max(0, int(cols[0]) - pad)
    x1 = min(w, int(cols[-1]) + 1 + pad)
    return y0, y1, x0, x1


def check_resolution_and_aspect(
    img: LoadedImage, cfg: ResolutionGateConfig
) -> GateResult:
    if not cfg.enabled:
        return GateResult(gate="resolution", status="SKIPPED", message="Disabled by policy")
    if img.width <= 0 or img.height <= 0 or img.rgb.size == 0:
        return GateResult(
            gate="resolution",
            status="REJECT",
            reason_code="RESOLUTION_TOO_LOW",
            metrics={"width": img.width, "height": img.height},
            message=f"Invalid empty image dimensions {img.width}x{img.height}",
        )

    ratio = img.width / float(img.height)
    metrics: dict[str, float | int | bool | str] = {
        "width": img.width,
        "height": img.height,
        "aspect_ratio": round(ratio, 4),
    }

    if img.width < cfg.min_width or img.height < cfg.min_height:
        return GateResult(
            gate="resolution",
            status="REJECT",
            reason_code="RESOLUTION_TOO_LOW",
            metrics=metrics,
            message=f"Resolution {img.width}x{img.height} below minimum {cfg.min_width}x{cfg.min_height}",
        )

    if cfg.aspect_ratio is not None:
        w_part, h_part = cfg.aspect_ratio.split(":")
        target = float(w_part) / float(h_part)
        rel_err = abs(ratio - target) / target
        metrics["target_aspect_ratio"] = round(target, 4)
        metrics["aspect_rel_error"] = round(rel_err, 4)
        if rel_err > cfg.aspect_tolerance:
            return GateResult(
                gate="resolution",
                status="REJECT",
                reason_code="ASPECT_RATIO_MISMATCH",
                metrics=metrics,
                message=f"Aspect ratio {ratio:.3f} deviates from {cfg.aspect_ratio} ({target:.3f}) by {rel_err:.1%}",
            )

    return GateResult(gate="resolution", status="PASS", metrics=metrics, message="OK")


def check_sharpness_blur(
    img: LoadedImage,
    cfg: BlurGateConfig,
    mask: np.ndarray | None = None,
    luma: np.ndarray | None = None,
) -> GateResult:
    if not cfg.enabled:
        return GateResult(gate="blur", status="SKIPPED", message="Disabled by policy")

    if img.width < 3 or img.height < 3:
        return GateResult(
            gate="blur",
            status="REJECT",
            reason_code="IMAGE_TOO_SMALL",
            metrics={"width": img.width, "height": img.height},
            message="Image smaller than 3x3 cannot be evaluated for sharpness",
        )

    if cfg.scope == "locked_only":
        err = _check_mask_shape("blur", img, mask, scope="locked_only")
        if err is not None:
            return err

    luma_arr = luma if luma is not None else _rgb_to_luma(img.rgb)
    eval_mask = mask
    normalized_to: int | None = None
    if cfg.normalize_size is not None and min(img.width, img.height) > cfg.normalize_size:
        scale = cfg.normalize_size / float(min(img.width, img.height))
        nw = max(3, int(round(img.width * scale)))
        nh = max(3, int(round(img.height * scale)))
        luma_u8 = np.clip(np.rint(luma_arr), 0, 255).astype(np.uint8)
        luma_arr = np.asarray(
            Image.fromarray(luma_u8, mode="L").resize((nw, nh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        if eval_mask is not None:
            m_u8 = (eval_mask.astype(np.uint8) * 255)
            eval_mask = (
                np.asarray(
                    Image.fromarray(m_u8, mode="L").resize((nw, nh), Image.Resampling.NEAREST),
                    dtype=np.uint8,
                )
                > 127
            )
        normalized_to = cfg.normalize_size

    if cfg.denoise_before_laplacian and luma_arr.shape[0] >= 5 and luma_arr.shape[1] >= 5:
        _p1 = np.pad(luma_arr, ((0, 0), (1, 1)), mode="edge")
        _h = 0.25 * _p1[:, :-2] + 0.5 * _p1[:, 1:-1] + 0.25 * _p1[:, 2:]
        _p2 = np.pad(_h, ((1, 1), (0, 0)), mode="edge")
        luma_eval = 0.25 * _p2[:-2, :] + 0.5 * _p2[1:-1, :] + 0.25 * _p2[2:, :]
    else:
        luma_eval = luma_arr

    lap = (
        luma_eval[:-2, 1:-1]
        + luma_eval[2:, 1:-1]
        + luma_eval[1:-1, :-2]
        + luma_eval[1:-1, 2:]
        - 4.0 * luma_eval[1:-1, 1:-1]
    )

    used_scope = cfg.scope
    if cfg.scope == "locked_only":
        assert eval_mask is not None
        locked = ~eval_mask
        # Erode locked mask by full effective operator footprint radius (Laplacian + optional 3x3 denoise + optional BILINEAR downsample)
        erode_r = 1 + (1 if cfg.denoise_before_laplacian else 0) + (1 if normalized_to is not None else 0)
        eroded = _binary_erode(locked, erode_r)
        locked_interior = eroded[1:-1, 1:-1]
        interior_count = int(np.count_nonzero(locked_interior))
        if interior_count < 16:
            return GateResult(
                gate="blur",
                status="REJECT",
                reason_code="INVALID_MASK",
                metrics={"locked_interior_pixels": interior_count, "scope": "locked_only"},
                message="Locked interior has fewer than 16 pixels for locked_only blur check",
            )
        lap_var = float(np.var(lap[locked_interior]))
    else:
        lap_var = float(np.var(lap))

    if not math.isfinite(lap_var):
        return GateResult(
            gate="blur",
            status="REJECT",
            reason_code="BLUR_TOO_LOW",
            metrics={"laplacian_var": 0.0, "scope": used_scope},
            message="Non-finite Laplacian variance",
        )

    metrics: dict[str, float | int | bool | str] = {
        "laplacian_var": round(lap_var, 2),
        "min_laplacian_var": cfg.min_laplacian_var,
        "scope": used_scope,
        "denoise_before_laplacian": cfg.denoise_before_laplacian,
    }
    if normalized_to is not None:
        metrics["normalized_to"] = normalized_to

    if lap_var < cfg.min_laplacian_var:
        return GateResult(
            gate="blur",
            status="REJECT",
            reason_code="BLUR_TOO_LOW",
            metrics=metrics,
            message=f"Laplacian variance {lap_var:.2f} below threshold {cfg.min_laplacian_var:.2f}",
        )

    return GateResult(gate="blur", status="PASS", metrics=metrics, message="OK")


def check_exposure_clipping(
    img: LoadedImage, cfg: ClippingGateConfig, mask: np.ndarray | None = None
) -> GateResult:
    if not cfg.enabled:
        return GateResult(gate="clipping", status="SKIPPED", message="Disabled by policy")

    used_scope = cfg.scope
    if cfg.scope == "locked_only":
        err = _check_mask_shape("clipping", img, mask, scope="locked_only")
        if err is not None:
            return err
        assert mask is not None
        locked = ~mask.astype(bool, copy=False)
        if not np.any(locked):
            return GateResult(
                gate="clipping",
                status="REJECT",
                reason_code="INVALID_MASK",
                metrics={"locked_pixels": 0, "scope": "locked_only"},
                message="Mask has zero locked pixels for locked_only clipping check",
            )
        r = img.rgb[:, :, 0][locked]
        g = img.rgb[:, :, 1][locked]
        b = img.rgb[:, :, 2][locked]
    else:
        r = img.rgb[:, :, 0]
        g = img.rgb[:, :, 1]
        b = img.rgb[:, :, 2]

    total = float(r.size)
    min_ch = np.minimum(np.minimum(r, g), b)
    max_ch = np.maximum(np.maximum(r, g), b)
    blown_pct = 100.0 * float(np.count_nonzero(min_ch >= cfg.highlight_threshold)) / total
    crush_pct = 100.0 * float(np.count_nonzero(max_ch <= cfg.shadow_threshold)) / total

    metrics: dict[str, float | int | bool | str] = {
        "highlight_clip_pct": round(blown_pct, 3),
        "shadow_crush_pct": round(crush_pct, 3),
        "scope": used_scope,
    }

    hi_fail = blown_pct > cfg.max_highlight_pct
    sh_fail = crush_pct > cfg.max_shadow_pct
    if hi_fail and sh_fail:
        metrics["shadow_crush_also_failed"] = True
        return GateResult(
            gate="clipping",
            status="REJECT",
            reason_code="HIGHLIGHT_CLIP",
            metrics=metrics,
            message=(
                f"Blown highlights {blown_pct:.2f}% (> {cfg.max_highlight_pct:.2f}%) and "
                f"crushed shadows {crush_pct:.2f}% (> {cfg.max_shadow_pct:.2f}%) ({used_scope})"
            ),
        )
    if hi_fail:
        return GateResult(
            gate="clipping",
            status="REJECT",
            reason_code="HIGHLIGHT_CLIP",
            metrics=metrics,
            message=f"Blown highlights {blown_pct:.2f}% exceed limit {cfg.max_highlight_pct:.2f}% ({used_scope})",
        )
    if sh_fail:
        return GateResult(
            gate="clipping",
            status="REJECT",
            reason_code="SHADOW_CRUSH",
            metrics=metrics,
            message=f"Crushed shadows {crush_pct:.2f}% exceed limit {cfg.max_shadow_pct:.2f}% ({used_scope})",
        )

    return GateResult(gate="clipping", status="PASS", metrics=metrics, message="OK")


def check_flat_frame(
    img: LoadedImage,
    cfg: FlatFrameGateConfig,
    luma: np.ndarray | None = None,
) -> GateResult:
    """Detect VAE NaN black frames, CFG explosion fog, or unconverged flat solid-color T2I frames."""
    if not cfg.enabled:
        return GateResult(gate="flat_frame", status="SKIPPED", message="Disabled by policy")

    luma_arr = luma if luma is not None else _rgb_to_luma(img.rgb)
    # Fast 256-bin histogram for exact-to-1-level p1/p99 and mean/std (avoids O(M) np.percentile partition copy)
    q = np.clip(luma_arr, 0.0, 255.0).astype(np.uint8)
    hist = np.bincount(q.ravel(), minlength=256).astype(np.float64)
    total = float(q.size)
    bins = np.arange(256, dtype=np.float64)
    mean_v = float(np.dot(hist, bins) / total)
    var_v = float(np.dot(hist, (bins - mean_v) ** 2) / total)
    luma_std = math.sqrt(max(var_v, 0.0))
    cdf = np.cumsum(hist)
    p1 = float(np.searchsorted(cdf, 0.01 * total))
    p99 = float(np.searchsorted(cdf, 0.99 * total))
    dyn_range = float(p99 - p1)

    metrics: dict[str, float | int | bool | str] = {
        "luma_std": round(luma_std, 2),
        "dynamic_range_p99_p1": round(dyn_range, 2),
        "min_luma_std": cfg.min_luma_std,
        "min_dynamic_range": cfg.min_dynamic_range,
    }

    if luma_std < cfg.min_luma_std or dyn_range < cfg.min_dynamic_range:
        return GateResult(
            gate="flat_frame",
            status="REJECT",
            reason_code="FLAT_FRAME",
            metrics=metrics,
            message=(
                f"Low-contrast/collapsed frame (std={luma_std:.2f} < {cfg.min_luma_std:.2f} "
                f"or p99-p1={dyn_range:.2f} < {cfg.min_dynamic_range:.2f})"
            ),
        )

    return GateResult(gate="flat_frame", status="PASS", metrics=metrics, message="OK")


def _count_solid_edge_lines(
    rgb: np.ndarray,
    axis: int,
    from_end: bool,
    std_thresh: float,
    color_tol: float = 8.0,
    min_inner_step: float = 12.0,
) -> int:
    """Count contiguous uniform-color border lines inward from one edge, requiring a sharp inner step."""
    length = rgb.shape[axis]
    max_scan = length // 2
    if max_scan <= 0:
        return 0

    indices = range(length - 1, length - 1 - max_scan, -1) if from_end else range(max_scan)
    ref_mean: np.ndarray | None = None
    count = 0
    last_idx = -1
    for idx in indices:
        line = (rgb[idx, :, :] if axis == 0 else rgb[:, idx, :]).astype(np.float32)
        line_std = float(np.max(np.std(line, axis=0)))
        line_mean = np.mean(line, axis=0)
        if line_std > std_thresh:
            break
        if ref_mean is None:
            ref_mean = line_mean
        elif float(np.max(np.abs(line_mean - ref_mean))) > color_tol:
            break
        count += 1
        last_idx = idx

    if count <= 0 or ref_mean is None:
        return 0
    # Require a sharp discontinuity between the solid border and the adjacent interior content
    # (prevents crushed-black scenes or smooth studio backdrops from falsely firing UNEXPECTED_BORDER).
    if min_inner_step > 0.0:
        inner_idx = (last_idx - 1) if from_end else (last_idx + 1)
        if 0 <= inner_idx < length:
            inner_line = (rgb[inner_idx, :, :] if axis == 0 else rgb[:, inner_idx, :]).astype(np.float32)
            step_diff = float(np.mean(np.max(np.abs(inner_line - ref_mean), axis=-1)))
            if step_diff < min_inner_step:
                return 0
        else:
            # Uniform all the way to image midline -> flat/crushed frame, not a letterbox border
            return 0
    return count


def _detect_center_collage_seam(luma: np.ndarray, jump_thresh: float) -> tuple[bool, str, float]:
    """Vectorized detection of full-span vertical/horizontal panel split seams at 1/2, 1/3, and 2/3."""
    h, w = luma.shape
    if h < 64 or w < 64:
        return False, "none", 0.0

    best_jump = 0.0
    best_axis = "none"

    def _scan_axis(mat: np.ndarray, cut_label: str, gutter_label: str) -> None:
        nonlocal best_jump, best_axis
        length = mat.shape[1]
        zones = (
            (max(3, int(0.45 * length)), min(length - 3, int(0.55 * length))),
            (max(3, int(0.32 * length)), min(length - 3, int(0.35 * length))),
            (max(3, int(0.65 * length)), min(length - 3, int(0.68 * length))),
        )
        for lo, hi in zones:
            if hi < lo:
                continue
            sl = slice(lo, hi + 1)
            sl_m1 = slice(lo - 1, hi)
            sl_m2 = slice(lo - 2, hi - 1)
            sl_p1 = slice(lo + 1, hi + 2)
            diff_seam = np.abs(mat[:, sl] - mat[:, sl_m1])
            diff_left = np.abs(mat[:, sl_m1] - mat[:, sl_m2])
            diff_right = np.abs(mat[:, sl_p1] - mat[:, sl])
            mean_seam = np.mean(diff_seam, axis=0)
            mean_adj = 0.5 * (np.mean(diff_left, axis=0) + np.mean(diff_right, axis=0))
            consistent = np.mean(diff_seam >= 0.5 * jump_thresh, axis=0)
            cut_mask = (mean_seam >= jump_thresh) & (mean_seam >= 3.5 * np.maximum(mean_adj, 1.5)) & (consistent >= 0.75)
            if np.any(cut_mask):
                cand_val = float(np.max(mean_seam[cut_mask]))
                if cand_val > best_jump:
                    best_jump = cand_val
                    best_axis = cut_label

            # Multi-pixel solid gutter divider check (supports 1px..32px gutters on 2K+ collages)
            col_std = np.std(mat[:, sl], axis=0)
            low_std_idx = np.flatnonzero(col_std <= 6.0)
            if low_std_idx.size > 0:
                # Group contiguous low-std runs
                splits = np.where(np.diff(low_std_idx) > 1)[0] + 1
                for run in np.split(low_std_idx, splits):
                    if run.size > 32:
                        continue
                    g_left = lo + int(run[0])
                    g_right = lo + int(run[-1])
                    if g_left - 2 >= 0 and g_right + 2 < length:
                        c_mean = float(np.mean(mat[:, g_left : g_right + 1]))
                        l_diff = float(np.mean(np.abs(mat[:, g_left - 2] - c_mean)))
                        r_diff = float(np.mean(np.abs(mat[:, g_right + 2] - c_mean)))
                        gc = min(l_diff, r_diff)
                        if gc >= jump_thresh and gc > best_jump:
                            best_jump = gc
                            best_axis = gutter_label

    _scan_axis(luma, "vertical_cut", "vertical_gutter")
    _scan_axis(luma.T, "horizontal_cut", "horizontal_gutter")
    return best_axis != "none", best_axis, best_jump



def _immerkaer_patch_sigma(
    channel: np.ndarray,
    luma_ref: np.ndarray,
    percentile: float,
) -> tuple[float, float]:
    # Separable 1D [1, -2, 1] x [1, -2, 1]^T in float32 (4 slice ops instead of 9)
    ch = channel.astype(np.float32, copy=False)
    two = np.float32(2.0)
    hx = ch[:, :-2] - two * ch[:, 1:-1] + ch[:, 2:]
    resp = hx[:-2, :] - two * hx[1:-1, :] + hx[2:, :]
    abs_resp = np.abs(resp)
    scale = math.sqrt(math.pi / 2.0) / 6.0
    global_sigma = float(np.mean(abs_resp) * scale)

    bh = (abs_resp.shape[0] // 16) * 16
    bw = (abs_resp.shape[1] // 16) * 16
    if bh >= 16 and bw >= 16:
        blocks = abs_resp[:bh, :bw].reshape(bh // 16, 16, bw // 16, 16).mean(axis=(1, 3)) * scale
        l_blocks = luma_ref[1 : 1 + bh, 1 : 1 + bw].reshape(bh // 16, 16, bw // 16, 16).mean(axis=(1, 3))
        valid = blocks[(l_blocks >= 12.0) & (l_blocks <= 243.0)]
        if valid.size == 0:
            valid = blocks.ravel()
        patch_sigma = float(np.percentile(valid, percentile))
    else:
        patch_sigma = global_sigma
    return patch_sigma, global_sigma


def check_noise(
    img: LoadedImage, cfg: NoiseGateConfig, luma: np.ndarray | None = None
) -> GateResult:
    """Detect excessive Gaussian/sensor/chroma noise via Immerkaer 3x3 kernel with crushed-block exclusion."""
    if not cfg.enabled:
        return GateResult(gate="noise", status="SKIPPED", message="Disabled by policy")
    if img.width < 3 or img.height < 3:
        return GateResult(gate="noise", status="PASS", metrics={"patch_noise_sigma": 0.0}, message="Image < 3px")

    gray = (luma if luma is not None else _rgb_to_luma(img.rgb)).astype(np.float32)
    luma_patch, global_sigma = _immerkaer_patch_sigma(gray, gray, cfg.patch_percentile)

    chroma_patch = 0.0
    if cfg.include_chroma:
        cb = np.float32(0.564) * (img.rgb[:, :, 2].astype(np.float32) - gray)
        cr = np.float32(0.713) * (img.rgb[:, :, 0].astype(np.float32) - gray)
        cb_sig, _ = _immerkaer_patch_sigma(cb, gray, cfg.patch_percentile)
        cr_sig, _ = _immerkaer_patch_sigma(cr, gray, cfg.patch_percentile)
        chroma_patch = float(math.hypot(cb_sig, cr_sig))
        patch_sigma = float(math.hypot(luma_patch, chroma_patch))
    else:
        patch_sigma = luma_patch

    metrics: dict[str, float | int | bool | str] = {
        "patch_noise_sigma": round(patch_sigma, 2),
        "luma_noise_sigma": round(luma_patch, 2),
        "chroma_noise_sigma": round(chroma_patch, 2),
        "global_noise_sigma": round(global_sigma, 2),
        "max_noise_sigma": cfg.max_noise_sigma,
        "patch_percentile": cfg.patch_percentile,
    }

    if patch_sigma > cfg.max_noise_sigma:
        return GateResult(
            gate="noise",
            status="REJECT",
            reason_code="EXCESSIVE_NOISE",
            metrics=metrics,
            message=(
                f"Estimated noise sigma {patch_sigma:.2f} (p{int(cfg.patch_percentile)}) "
                f"exceeds threshold {cfg.max_noise_sigma:.2f}"
            ),
        )

    return GateResult(gate="noise", status="PASS", metrics=metrics, message="OK")

def check_border_collage(
    img: LoadedImage,
    cfg: BorderCollageGateConfig,
    luma: np.ndarray | None = None,
) -> GateResult:
    """Detect accidental solid letterbox borders and 2x1/1x2/2x2 multi-panel collage splits."""
    if not cfg.enabled:
        return GateResult(gate="border_collage", status="SKIPPED", message="Disabled by policy")

    top_px = _count_solid_edge_lines(
        img.rgb, axis=0, from_end=False, std_thresh=cfg.border_std_threshold, min_inner_step=cfg.min_inner_step
    )
    bot_px = _count_solid_edge_lines(
        img.rgb, axis=0, from_end=True, std_thresh=cfg.border_std_threshold, min_inner_step=cfg.min_inner_step
    )
    left_px = _count_solid_edge_lines(
        img.rgb, axis=1, from_end=False, std_thresh=cfg.border_std_threshold, min_inner_step=cfg.min_inner_step
    )
    right_px = _count_solid_edge_lines(
        img.rgb, axis=1, from_end=True, std_thresh=cfg.border_std_threshold, min_inner_step=cfg.min_inner_step
    )

    top_pct = 100.0 * top_px / float(img.height)
    bot_pct = 100.0 * bot_px / float(img.height)
    left_pct = 100.0 * left_px / float(img.width)
    right_pct = 100.0 * right_px / float(img.width)
    max_border = max(top_pct, bot_pct, left_pct, right_pct)

    metrics: dict[str, float | int | bool | str] = {
        "top_border_pct": round(top_pct, 2),
        "bottom_border_pct": round(bot_pct, 2),
        "left_border_pct": round(left_pct, 2),
        "right_border_pct": round(right_pct, 2),
        "max_border_pct": round(max_border, 2),
    }

    is_grid = False
    seam_type = "none"
    seam_score = 0.0
    if cfg.check_collage_grid:
        luma_arr = luma if luma is not None else _rgb_to_luma(img.rgb)
        is_grid, seam_type, seam_score = _detect_center_collage_seam(luma_arr, cfg.seam_jump_threshold)
        metrics["collage_seam_type"] = seam_type
        metrics["collage_seam_score"] = round(seam_score, 2)

    sym_v = top_pct > cfg.max_border_pct and bot_pct > 0.5 * cfg.max_border_pct
    sym_v2 = bot_pct > cfg.max_border_pct and top_pct > 0.5 * cfg.max_border_pct
    sym_h = left_pct > cfg.max_border_pct and right_pct > 0.5 * cfg.max_border_pct
    sym_h2 = right_pct > cfg.max_border_pct and left_pct > 0.5 * cfg.max_border_pct
    is_symmetric = sym_v or sym_v2 or sym_h or sym_h2
    extreme_single = max_border >= max(cfg.max_border_pct * 2.5, 12.0)
    metrics["border_symmetric"] = is_symmetric
    border_triggered = (
        (is_symmetric or extreme_single)
        if cfg.require_symmetric_border
        else (max_border > cfg.max_border_pct)
    )
    if border_triggered:
        return GateResult(
            gate="border_collage",
            status="REJECT",
            reason_code="UNEXPECTED_BORDER",
            metrics=metrics,
            message=f"Solid edge border {max_border:.1f}% exceeds limit {cfg.max_border_pct:.1f}% (symmetric={is_symmetric})",
        )
    if is_grid:
        return GateResult(
            gate="border_collage",
            status="REJECT",
            reason_code="COLLAGE_GRID",
            metrics=metrics,
            message=f"Detected multi-panel collage split ({seam_type}, score={seam_score:.1f})",
        )

    return GateResult(gate="border_collage", status="PASS", metrics=metrics, message="OK")


def compute_dhash(img: LoadedImage) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) for batch mode-collapse deduplication."""
    pil_gray = Image.fromarray(img.rgb, mode="RGB").convert("L").resize(
        (9, 8), Image.Resampling.BILINEAR
    )
    arr = np.asarray(pil_gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]  # shape (8, 8) -> 64 bits
    bits = diff.reshape(-1)
    h_val = 0
    for b in bits:
        h_val = (h_val << 1) | int(bool(b))
    return h_val


def hamming_distance(h1: int, h2: int) -> int:
    """Compute Hamming distance between two 64-bit integer hashes."""
    return (h1 ^ h2).bit_count()


def check_mask_lock(
    candidate: LoadedImage,
    reference: LoadedImage,
    mask: np.ndarray,
    cfg: MaskLockGateConfig,
) -> GateResult:
    """Verify pixels outside an arbitrary boolean editable mask remain locked to reference."""
    if not cfg.enabled:
        return GateResult(gate="mask_lock", status="SKIPPED", message="Disabled by policy")

    err = _check_pair_dims("mask_lock", candidate, reference) or _check_mask_shape("mask_lock", reference, mask, ref_label="reference")
    if err is not None:
        return err

    assert mask is not None
    locked = ~mask.astype(bool, copy=False)
    locked_count = int(np.count_nonzero(locked))
    editable_count = int(np.count_nonzero(mask))
    if locked_count == 0 or editable_count == 0:
        return GateResult(
            gate="mask_lock",
            status="REJECT",
            reason_code="INVALID_MASK",
            metrics={"locked_pixels": locked_count, "editable_pixels": editable_count},
            message="Mask is all-locked or all-editable; refusing silent PASS (check mask_semantics)",
        )

    eval_locked = locked
    if cfg.interior_erode_px > 0:
        # Erode only away from editable seam so border-touching SKUs are not clipped at frame edges
        eval_locked = locked & (~_binary_dilate(mask, cfg.interior_erode_px))
        eval_count = int(np.count_nonzero(eval_locked))
        if eval_count == 0:
            return GateResult(
                gate="mask_lock",
                status="REJECT",
                reason_code="INVALID_MASK",
                metrics={
                    "locked_pixels": locked_count,
                    "eroded_locked_pixels": 0,
                    "interior_erode_px": cfg.interior_erode_px,
                },
                message="interior_erode_px eroded all locked pixels; reduce interior_erode_px or check mask",
            )
    else:
        eval_count = locked_count

    c_lock = candidate.rgb[eval_locked].astype(np.int16)
    r_lock = reference.rgb[eval_locked].astype(np.int16)
    max_ch_diff = np.max(np.abs(c_lock - r_lock), axis=-1)
    leaked_count = int(np.count_nonzero(max_ch_diff > cfg.pixel_tolerance))
    leaked_pct = 100.0 * float(leaked_count) / float(eval_count)

    metrics: dict[str, float | int | bool | str] = {
        "locked_pixels": eval_count,
        "interior_erode_px": cfg.interior_erode_px,
        "outside_diff_pixels": leaked_count,
        "outside_diff_pct": round(leaked_pct, 5),
        "max_outside_pixel_diff": int(np.max(max_ch_diff)),
    }

    if leaked_pct > cfg.max_outside_diff_pct:
        return GateResult(
            gate="mask_lock",
            status="REJECT",
            reason_code="MASK_LEAK",
            metrics=metrics,
            message=f"{leaked_count} locked pixels ({leaked_pct:.4f}%) drifted beyond tolerance {cfg.pixel_tolerance}",
        )

    return GateResult(gate="mask_lock", status="PASS", metrics=metrics, message="OK")


def _block_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute SSIM on a single 1D/2D luminance sample in [0, 255]."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = float(np.mean(a))
    mu_b = float(np.mean(b))
    var_a = float(np.var(a))
    var_b = float(np.var(b))
    cov_ab = float(np.mean((a - mu_a) * (b - mu_b)))
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    return float(num / den) if den > 0 else 1.0


def check_windowed_ssim(
    candidate: LoadedImage,
    reference: LoadedImage,
    cfg: WindowedSSIMConfig,
    mask: np.ndarray | None = None,
    luma_c: np.ndarray | None = None,
    luma_r: np.ndarray | None = None,
) -> GateResult:
    """Block-windowed SSIM catching localized face/SKU/logo distortion without edge drop or bg leak."""
    if not cfg.enabled:
        return GateResult(gate="windowed_ssim", status="SKIPPED", message="Disabled by policy")

    err = _check_pair_dims("windowed_ssim", candidate, reference)
    if err is not None:
        return err

    h, w = reference.height, reference.width
    locked: np.ndarray | None = None
    if mask is not None:
        m_err = _check_mask_shape("windowed_ssim", reference, mask, ref_label="reference")
        if m_err is not None:
            return m_err
        assert mask is not None
        locked = ~mask.astype(bool, copy=False)
        if not np.any(locked):
            return GateResult(
                gate="windowed_ssim",
                status="REJECT",
                reason_code="INVALID_MASK",
                metrics={"locked_pixels": 0},
                message="Mask has zero locked pixels for windowed SSIM; refusing unmasked fallback",
            )

    lc = luma_c if luma_c is not None else _rgb_to_luma(candidate.rgb)
    lr = luma_r if luma_r is not None else _rgb_to_luma(reference.rgb)
    ws = min(cfg.window_size, h, w)

    # Cover right & bottom boundaries cleanly so zero edge pixels are silently skipped
    ys = list(range(0, h - ws + 1, ws))
    if ys[-1] != h - ws:
        ys.append(h - ws)
    xs = list(range(0, w - ws + 1, ws))
    if xs[-1] != w - ws:
        xs.append(w - ws)

    scores: list[float] = []
    if locked is None and h % ws == 0 and w % ws == 0:
        # Vectorized fast path for exact-divisible unmasked grids (e.g. 512/1024/2048 with ws=64)
        ny, nx = h // ws, w // ws
        bc = lc.reshape(ny, ws, nx, ws).transpose(0, 2, 1, 3).reshape(-1, ws * ws)
        br = lr.reshape(ny, ws, nx, ws).transpose(0, 2, 1, 3).reshape(-1, ws * ws)
        c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
        mu_a, mu_b = bc.mean(axis=1), br.mean(axis=1)
        da, db = bc - mu_a[:, None], br - mu_b[:, None]
        var_a, var_b, cov = (da * da).mean(axis=1), (db * db).mean(axis=1), (da * db).mean(axis=1)
        den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
        ssim_vec = np.where(den > 0, ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / np.where(den > 0, den, 1.0), 1.0)
        scores = ssim_vec.tolist()
    else:
        for y in ys:
            for x in xs:
                blk_c = lc[y : y + ws, x : x + ws]
                blk_r = lr[y : y + ws, x : x + ws]
                if locked is not None:
                    blk_lock = locked[y : y + ws, x : x + ws]
                    if float(np.mean(blk_lock)) < 0.25:
                        continue
                    scores.append(_block_ssim(blk_c[blk_lock], blk_r[blk_lock]))
                else:
                    scores.append(_block_ssim(blk_c, blk_r))

    if not scores:
        if locked is not None:
            scores.append(_block_ssim(lc[locked], lr[locked]))
        else:
            scores.append(_block_ssim(lc, lr))

    mean_ssim = float(np.mean(scores))
    min_ssim = float(np.min(scores))
    metrics: dict[str, float | int | bool | str] = {
        "windows_evaluated": len(scores),
        "mean_ssim": round(mean_ssim, 4),
        "min_window_ssim": round(min_ssim, 4),
    }

    if min_ssim < cfg.min_window_ssim:
        return GateResult(
            gate="windowed_ssim",
            status="REJECT",
            reason_code="LOCAL_STRUCTURE_DRIFT",
            metrics=metrics,
            message=f"Worst block SSIM {min_ssim:.4f} below min_window_ssim {cfg.min_window_ssim:.4f}",
        )
    if mean_ssim < cfg.min_mean_ssim:
        return GateResult(
            gate="windowed_ssim",
            status="REJECT",
            reason_code="MEAN_STRUCTURE_DRIFT",
            metrics=metrics,
            message=f"Mean block SSIM {mean_ssim:.4f} below min_mean_ssim {cfg.min_mean_ssim:.4f}",
        )

    return GateResult(gate="windowed_ssim", status="PASS", metrics=metrics, message="OK")


def check_edge_fringe(
    candidate: LoadedImage,
    mask: np.ndarray,
    cfg: EdgeFringeGateConfig,
    luma: np.ndarray | None = None,
) -> GateResult:
    """Detect bright white cutout fringe halos along an arbitrary Alpha Mask seam using local baselines."""
    if not cfg.enabled:
        return GateResult(gate="edge_fringe", status="SKIPPED", message="Disabled by policy")

    shape_err = _check_mask_shape("edge_fringe", candidate, mask)
    if shape_err is not None:
        return shape_err

    assert mask is not None
    locked = ~mask.astype(bool, copy=False)
    locked_count = int(np.count_nonzero(locked))
    editable_count = int(np.count_nonzero(mask))
    if locked_count == 0 or editable_count == 0:
        return GateResult(
            gate="edge_fringe",
            status="REJECT",
            reason_code="INVALID_MASK",
            metrics={"locked_pixels": locked_count, "editable_pixels": editable_count},
            message="Mask has no seam (all-locked or all-editable); refusing silent PASS",
        )

    rw = cfg.ring_width
    # Crop strictly to locked-region bounding box + ring padding for dramatic speedup on 1024px+ images
    y0, y1, x0, x1 = _mask_bbox(locked, pad=rw + 16)
    locked_roi = locked[y0:y1, x0:x1]
    mask_roi = mask[y0:y1, x0:x1]

    dil_seam = _binary_dilate(locked_roi, rw)
    seam_band = dil_seam & mask_roi

    # Local outer background ring and inner SKU ring (prevents a white cap from blinding dark edges)
    dil_outer_inner = _binary_dilate(locked_roi, rw + 2)
    dil_outer_far = _binary_dilate(locked_roi, rw + 8)
    bg_ring = dil_outer_far & (~dil_outer_inner) & mask_roi
    if not np.any(bg_ring):
        bg_ring = mask_roi & (~dil_seam)

    dil_mask_inner = _binary_dilate(mask_roi, rw + 4)
    sku_ring = dil_mask_inner & locked_roi

    seam_count = int(np.count_nonzero(seam_band))
    if seam_count == 0 or not np.any(bg_ring) or not np.any(sku_ring):
        return GateResult(
            gate="edge_fringe",
            status="SKIPPED",
            metrics={"seam_pixels": seam_count, "fringe_pixels": 0, "fringe_pct": 0.0},
            message="Insufficient seam/ring pixels to evaluate edge fringe",
        )

    luma_full = luma if luma is not None else _rgb_to_luma(candidate.rgb)
    luma_roi = luma_full[y0:y1, x0:x1]
    bg_local, bg_cnt = _masked_box_mean(luma_roi, bg_ring, radius=rw + 6)
    sku_local, sku_cnt = _masked_box_mean(luma_roi, sku_ring, radius=rw + 6)

    global_bg = float(np.median(luma_roi[bg_ring]))
    global_sku = float(np.median(luma_roi[sku_ring]))
    bg_ref = np.where(bg_cnt > 0.5, bg_local, np.float32(global_bg))
    sku_ref = np.where(sku_cnt > 0.5, sku_local, np.float32(global_sku))
    local_baseline = np.maximum(bg_ref, sku_ref)

    seam_luma = luma_roi[seam_band]
    seam_base = local_baseline[seam_band]
    is_fringe = (seam_luma >= cfg.min_fringe_luma) & (
        seam_luma > seam_base + cfg.luma_spike_threshold
    )
    fringe_count = int(np.count_nonzero(is_fringe))
    fringe_pct = 100.0 * float(fringe_count) / float(seam_count)

    metrics: dict[str, float | int | bool | str] = {
        "seam_pixels": seam_count,
        "fringe_pixels": fringe_count,
        "fringe_pct": round(fringe_pct, 3),
        "bg_ring_median_luma": round(global_bg, 1),
        "sku_ring_median_luma": round(global_sku, 1),
    }

    if fringe_pct > cfg.max_fringe_pct:
        return GateResult(
            gate="edge_fringe",
            status="REJECT",
            reason_code="EDGE_WHITE_FRINGE",
            metrics=metrics,
            message=f"Detected {fringe_pct:.1f}% bright white fringe along mask seam (limit {cfg.max_fringe_pct:.1f}%)",
        )

    if cfg.detect_dark_fringe:
        local_dark_base = np.minimum(bg_ref, sku_ref)[seam_band]
        is_dark = (seam_luma <= cfg.max_dark_fringe_luma) & (
            seam_luma < local_dark_base - cfg.luma_spike_threshold
        )
        dark_count = int(np.count_nonzero(is_dark))
        dark_pct = 100.0 * float(dark_count) / float(seam_count)
        metrics["dark_fringe_pixels"] = dark_count
        metrics["dark_fringe_pct"] = round(dark_pct, 3)
        if dark_pct > cfg.max_fringe_pct:
            return GateResult(
                gate="edge_fringe",
                status="REJECT",
                reason_code="EDGE_DARK_FRINGE",
                metrics=metrics,
                message=f"Detected {dark_pct:.1f}% dark halo fringe along mask seam (limit {cfg.max_fringe_pct:.1f}%)",
            )

    return GateResult(gate="edge_fringe", status="PASS", metrics=metrics, message="OK")


def check_transparent_bg(img: LoadedImage, cfg: TransparentBgGateConfig) -> GateResult:
    """Audit RGBA alpha channel for missing alpha, empty cutouts, unexpected transparency, or dirty semi-transparent fog."""
    if not cfg.enabled:
        return GateResult(gate="transparent_bg", status="SKIPPED", message="Disabled by policy")

    if img.alpha is None:
        if cfg.require_alpha:
            return GateResult(
                gate="transparent_bg",
                status="REJECT",
                reason_code="ALPHA_MISSING",
                metrics={"has_alpha": False},
                message="Policy requires an RGBA alpha channel, but image is opaque",
            )
        return GateResult(
            gate="transparent_bg",
            status="PASS",
            metrics={"has_alpha": False},
            message="OK (opaque image)",
        )

    alpha = img.alpha
    total = float(alpha.size)
    trans_pct = 100.0 * float(np.count_nonzero(alpha == 0)) / total
    opaque_pct = 100.0 * float(np.count_nonzero(alpha >= 250)) / total
    semi_pct = 100.0 * float(np.count_nonzero((alpha > 0) & (alpha < 250))) / total

    metrics: dict[str, float | int | bool | str] = {
        "has_alpha": True,
        "transparent_pct": round(trans_pct, 2),
        "opaque_pct": round(opaque_pct, 2),
        "semi_transparent_pct": round(semi_pct, 2),
    }

    if opaque_pct < cfg.min_opaque_pct:
        return GateResult(
            gate="transparent_bg",
            status="REJECT",
            reason_code="EMPTY_ALPHA",
            metrics=metrics,
            message=f"Opaque foreground {opaque_pct:.2f}% below min_opaque_pct {cfg.min_opaque_pct:.2f}%",
        )
    if trans_pct > cfg.max_transparent_pct:
        return GateResult(
            gate="transparent_bg",
            status="REJECT",
            reason_code="UNEXPECTED_TRANSPARENCY",
            metrics=metrics,
            message=f"Transparent pixels {trans_pct:.2f}% exceed max_transparent_pct {cfg.max_transparent_pct:.2f}%",
        )
    if semi_pct > cfg.max_semi_transparent_pct:
        return GateResult(
            gate="transparent_bg",
            status="REJECT",
            reason_code="DIRTY_ALPHA_EDGE",
            metrics=metrics,
            message=f"Semi-transparent pixels {semi_pct:.2f}% exceed max_semi_transparent_pct {cfg.max_semi_transparent_pct:.2f}%",
        )
    return GateResult(gate="transparent_bg", status="PASS", metrics=metrics, message="OK")


def check_color_cast(img: LoadedImage, cfg: ColorCastGateConfig) -> GateResult:
    """Detect dead/stuck color channels and extreme global color cast."""
    if not cfg.enabled:
        return GateResult(gate="color_cast", status="SKIPPED", message="Disabled by policy")

    arr = img.rgb.astype(np.float32)
    means = np.mean(arr, axis=(0, 1))
    stds = np.std(arr, axis=(0, 1))
    imbalance = float(max(abs(means[0] - means[1]), abs(means[1] - means[2]), abs(means[0] - means[2])))
    min_std = float(np.min(stds))
    max_std = float(np.max(stds))

    metrics: dict[str, float | int | bool | str] = {
        "mean_r": round(float(means[0]), 2),
        "mean_g": round(float(means[1]), 2),
        "mean_b": round(float(means[2]), 2),
        "channel_imbalance": round(imbalance, 2),
        "min_channel_std": round(min_std, 2),
    }

    if min_std < cfg.min_channel_std and max_std >= cfg.min_channel_std * 3.0:
        return GateResult(
            gate="color_cast",
            status="REJECT",
            reason_code="DEAD_COLOR_CHANNEL",
            metrics=metrics,
            message=f"Detected dead/stuck color channel (min_std={min_std:.2f} < {cfg.min_channel_std:.2f})",
        )
    if imbalance > cfg.max_channel_imbalance:
        return GateResult(
            gate="color_cast",
            status="REJECT",
            reason_code="SEVERE_COLOR_CAST",
            metrics=metrics,
            message=f"Global RGB channel imbalance {imbalance:.2f} exceeds {cfg.max_channel_imbalance:.2f}",
        )
    return GateResult(gate="color_cast", status="PASS", metrics=metrics, message="OK")


def check_blockiness(
    img: LoadedImage,
    cfg: BlockinessGateConfig,
    luma: np.ndarray | None = None,
) -> GateResult:
    """No-reference 8x8 JPEG blockiness detector (phase-invariant 8-offset Wang, Sheikh & Bovik 2002 ratio)."""
    if not cfg.enabled:
        return GateResult(gate="blockiness", status="SKIPPED", message="Disabled by policy")

    luma_arr = luma if luma is not None else _rgb_to_luma(img.rgb)
    h, w = luma_arr.shape
    if h < 16 or w < 16:
        return GateResult(
            gate="blockiness",
            status="PASS",
            metrics={"blockiness_ratio": 1.0},
            message="Image too small for 8x8 blockiness",
        )

    dh = np.abs(np.diff(luma_arr, axis=1))
    dv = np.abs(np.diff(luma_arr, axis=0))

    def _axis_phase_stats(diff_arr: np.ndarray, axis_len: int, is_horiz: bool) -> tuple[float, float, float, int]:
        idx = np.arange(axis_len)
        means = [
            float(np.mean(diff_arr[:, (idx % 8) == p] if is_horiz else diff_arr[(idx % 8) == p, :]))
            for p in range(8)
        ]
        best_p = int(np.argmax(means))
        b_axis = means[best_p]
        a_axis = (sum(means) - b_axis) / 7.0
        # 0.25 luma floor prevents division blowup on flat synthetic stepped graphics
        ratio_axis = b_axis / max(a_axis, 0.25)
        return b_axis, a_axis, ratio_axis, best_p

    bh, ah, rh, ph = _axis_phase_stats(dh, dh.shape[1], True)
    bv, av, rv, pv = _axis_phase_stats(dv, dv.shape[0], False)

    if rh >= rv:
        b_val, a_val, ratio = bh, ah, rh
    else:
        b_val, a_val, ratio = bv, av, rv

    metrics: dict[str, float | int] = {
        "boundary_diff": round(b_val, 3),
        "interior_diff": round(a_val, 3),
        "blockiness_ratio": round(ratio, 3),
        "phase_x": ph,
        "phase_y": pv,
        "max_blockiness_ratio": cfg.max_blockiness_ratio,
        "min_boundary_diff": cfg.min_boundary_diff,
    }
    if b_val >= cfg.min_boundary_diff and ratio >= cfg.max_blockiness_ratio:
        return GateResult(
            gate="blockiness",
            status="REJECT",
            reason_code="EXCESSIVE_BLOCKINESS",
            metrics=metrics,
            message=(
                f"8x8 JPEG blockiness ratio {ratio:.2f} (boundary_diff={b_val:.2f}) "
                f"exceeds threshold {cfg.max_blockiness_ratio:.2f}"
            ),
        )
    return GateResult(gate="blockiness", status="PASS", metrics=metrics, message="OK")


def _fft_tile_peak_zscore(tile: np.ndarray) -> tuple[float, float, float]:
    h, w = tile.shape
    centered = tile - float(np.mean(tile))
    if float(np.std(centered)) < 1.0:
        return 0.0, 0.0, 0.0
    win = np.outer(np.hanning(h).astype(np.float32), np.hanning(w).astype(np.float32))
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(centered * win)))
    log_mag = 20.0 * np.log10(fft_mag + 1e-6)

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dy = np.abs(yy - cy)
    dx = np.abs(xx - cx)
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    min_r = 0.18 * float(min(h, w))
    hf_mask = (radius >= min_r) & (dy > 3) & (dx > 3)
    vals = log_mag[hf_mask]
    if vals.size < 16:
        return 0.0, 0.0, 0.0

    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    # 0.5 dB sigma floor prevents MAD collapse false positives on clean linear gradients/vectors
    sigma = max(1.4826 * mad, 0.5)
    peak = float(np.max(vals))
    peak_z = (peak - med) / sigma
    return peak_z, med, peak


def check_spectral_grid(
    img: LoadedImage,
    cfg: SpectralGridGateConfig,
    luma: np.ndarray | None = None,
) -> GateResult:
    """Detect severe periodic upsampling/checkerboard grid artifacts via native-resolution Hann-windowed 2D FFT."""
    if not cfg.enabled:
        return GateResult(gate="spectral_grid", status="SKIPPED", message="Disabled by policy")

    luma_arr = (luma if luma is not None else _rgb_to_luma(img.rgb)).astype(np.float32, copy=False)
    h0, w0 = luma_arr.shape
    if h0 < 32 or w0 < 32:
        return GateResult(
            gate="spectral_grid",
            status="PASS",
            hard_gate=cfg.hard_reject,
            metrics={"peak_zscore": 0.0},
            message="Image too small for FFT grid check",
        )

    size = cfg.analysis_size
    tiles: list[np.ndarray] = []
    if h0 <= size and w0 <= size:
        tiles.append(luma_arr)
    else:
        th = min(size, h0)
        tw = min(size, w0)
        cy0 = max(0, (h0 - th) // 2)
        cx0 = max(0, (w0 - tw) // 2)
        coords: list[tuple[int, int]] = [(cy0, cx0)]
        if h0 >= 2 * th and w0 >= 2 * tw:
            coords.extend([
                (max(0, h0 // 4 - th // 2), max(0, w0 // 4 - tw // 2)),
                (max(0, h0 // 4 - th // 2), min(w0 - tw, (3 * w0) // 4 - tw // 2)),
                (min(h0 - th, (3 * h0) // 4 - th // 2), max(0, w0 // 4 - tw // 2)),
                (min(h0 - th, (3 * h0) // 4 - th // 2), min(w0 - tw, (3 * w0) // 4 - tw // 2)),
            ])
        seen_c: set[tuple[int, int]] = set()
        for y0, x0 in coords:
            if (y0, x0) not in seen_c:
                seen_c.add((y0, x0))
                tiles.append(luma_arr[y0 : y0 + th, x0 : x0 + tw])

    best_z, best_med, best_peak = 0.0, 0.0, 0.0
    for tile in tiles:
        z, med, peak = _fft_tile_peak_zscore(tile)
        if z > best_z:
            best_z, best_med, best_peak = z, med, peak

    metrics: dict[str, float | int | bool] = {
        "peak_zscore": round(best_z, 2),
        "max_peak_zscore": cfg.max_peak_zscore,
        "hf_median_db": round(best_med, 2),
        "hf_peak_db": round(best_peak, 2),
        "tiles_evaluated": len(tiles),
        "hard_reject": cfg.hard_reject,
    }
    if best_z > cfg.max_peak_zscore:
        status: Literal["REVIEW", "REJECT"] = "REJECT" if cfg.hard_reject else "REVIEW"
        return GateResult(
            gate="spectral_grid",
            status=status,
            reason_code="PERIODIC_GRID_ARTIFACT",
            hard_gate=cfg.hard_reject,
            metrics=metrics,
            message=(
                f"Periodic high-frequency spectral peak z-score {best_z:.2f} "
                f"exceeds threshold {cfg.max_peak_zscore:.2f}"
            ),
        )
    return GateResult(gate="spectral_grid", status="PASS", hard_gate=cfg.hard_reject, metrics=metrics, message="OK")
