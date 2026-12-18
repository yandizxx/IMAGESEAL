"""Declarative YAML policy schema, strict validation, and bundled preset loader."""

from __future__ import annotations

import importlib.resources as ir
import ipaddress
import math
import urllib.parse
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, TypeVar

import yaml

from imageseal.io import PathSecurityError, check_no_symlink_in_path

_MAX_POLICY_BYTES = 1 * 1024 * 1024


class _NoAliasSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects anchors/aliases to block billion-laughs expansion bombs."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            ev = self.peek_event()
            raise yaml.composer.ComposerError(
                None, None, "YAML aliases are disabled in Imageseal policies", ev.start_mark
            )
        return super().compose_node(parent, index)


class PolicyError(ValueError):
    """Raised when an Imageseal YAML policy is malformed or out of bounds."""


@dataclass(frozen=True)
class ResolutionGateConfig:
    enabled: bool = True
    min_width: int = 256
    min_height: int = 256
    aspect_ratio: str | None = None
    aspect_tolerance: float = 0.05


@dataclass(frozen=True)
class BlurGateConfig:
    enabled: bool = True
    min_laplacian_var: float = 15.0
    scope: str = "full"  # "full" | "locked_only"
    normalize_size: int | None = 512  # canonical short-edge size for resolution-invariant sharpness
    denoise_before_laplacian: bool = False  # enabled by default in all bundled presets


@dataclass(frozen=True)
class ClippingGateConfig:
    enabled: bool = True
    max_highlight_pct: float = 8.0
    max_shadow_pct: float = 15.0
    highlight_threshold: int = 252
    shadow_threshold: int = 3
    scope: str = "full"  # "full" | "locked_only"


@dataclass(frozen=True)
class FlatFrameGateConfig:
    enabled: bool = False
    min_luma_std: float = 12.0
    min_dynamic_range: float = 40.0


@dataclass(frozen=True)
class BorderCollageGateConfig:
    enabled: bool = False
    max_border_pct: float = 4.0
    border_std_threshold: float = 4.0
    min_inner_step: float = 12.0
    require_symmetric_border: bool = True
    check_collage_grid: bool = True
    seam_jump_threshold: float = 28.0


@dataclass(frozen=True)
class NoiseGateConfig:
    enabled: bool = False
    max_noise_sigma: float = 6.5
    patch_percentile: float = 50.0
    include_chroma: bool = True


@dataclass(frozen=True)
class NearDuplicateGateConfig:
    enabled: bool = False
    max_hamming_distance: int = 5
    use_phash: bool = False
    max_phash_distance: int = 8
    ssim_verify_threshold: float | None = None
    embedding_verify_threshold: float | None = None
    index_path: str = ""
    whitelist_patterns: tuple[str, ...] = ()


@dataclass(frozen=True)
class TransparentBgGateConfig:
    enabled: bool = False
    require_alpha: bool = False
    max_transparent_pct: float = 100.0
    min_opaque_pct: float = 1.0
    max_semi_transparent_pct: float = 25.0


@dataclass(frozen=True)
class ColorCastGateConfig:
    enabled: bool = False
    max_channel_imbalance: float = 48.0
    min_channel_std: float = 3.0


@dataclass(frozen=True)
class BlockinessGateConfig:
    enabled: bool = False
    max_blockiness_ratio: float = 1.65
    min_boundary_diff: float = 1.5


@dataclass(frozen=True)
class SpectralGridGateConfig:
    enabled: bool = False
    max_peak_zscore: float = 8.5
    hard_reject: bool = False
    analysis_size: int = 256


@dataclass(frozen=True)
class MaskLockGateConfig:
    enabled: bool = False
    max_outside_diff_pct: float = 0.0
    pixel_tolerance: int = 1
    interior_erode_px: int = 0


@dataclass(frozen=True)
class EdgeFringeGateConfig:
    enabled: bool = False
    ring_width: int = 2
    max_fringe_pct: float = 12.0
    luma_spike_threshold: float = 35.0
    min_fringe_luma: float = 180.0
    detect_dark_fringe: bool = False
    max_dark_fringe_luma: float = 55.0


@dataclass(frozen=True)
class WindowedSSIMConfig:
    enabled: bool = False
    window_size: int = 64
    min_mean_ssim: float = 0.85
    min_window_ssim: float = 0.70


@dataclass(frozen=True)
class ONNXEmbeddingConfig:
    enabled: bool = False
    required: bool = False
    model_path: str = ""
    input_size: int = 112
    input_layout: str = "auto"  # "auto" | "nchw" | "nhwc"
    color_order: str = "rgb"  # "rgb" | "bgr"
    scale_0_1: bool = True
    resize_mode: str = "center_crop"  # "center_crop" | "stretch"
    pooling: str = "cls"  # "cls" | "mean"
    output_index: int = 0
    min_cosine: float = 0.75
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "dml"



@dataclass(frozen=True)
class FaceIdentityGateConfig:
    enabled: bool = False
    required: bool = False
    check_clones: bool = True
    detector_arch: str = "auto"  # "auto" | "scrfd" | "ultraface" | "xyxy_score"
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "dml"
    detector_model_path: str = ""
    recognizer_model_path: str = ""
    detector_input_size: int = 640
    recognizer_input_size: int = 112
    detector_color_order: str = "bgr"  # "rgb" | "bgr" (detector preprocessing)
    detector_mean: tuple[float, float, float] | None = None
    detector_std: tuple[float, float, float] | None = None
    min_det_score: float = 0.65
    min_face_px: int = 40
    nms_iou_threshold: float = 0.45
    max_faces: int = 12
    clone_review_cosine: float = 0.48
    clone_reject_cosine: float = 0.60
    cast_reject_cosine: float = 0.35
    cast_review_cosine: float = 0.45
    color_order: str = "rgb"  # "rgb" | "bgr" (recognizer preprocessing)
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5)  # recognizer mean
    std: tuple[float, float, float] = (0.5, 0.5, 0.5)  # recognizer std


@dataclass(frozen=True)
class VLMJudgeGateConfig:
    enabled: bool = False
    required: bool = False
    provider: str = "none"  # "none" | "openai_compat" | "gemini"
    model: str = ""
    base_url: str = ""
    api_key_env: str = ""
    timeout_s: float = 20.0
    max_image_px: int = 1024
    skip_if_l1_rejected: bool = True
    check_mode: str = "text_logic"  # "text_logic" | "physical_logic" | "text_and_physics" | "custom"
    strict_physics_reject: bool = False
    min_reject_confidence: float = 0.75
    physics_profile: str = "photorealistic"  # "photorealistic" | "product" | "stylized"
    max_retries: int = 1
    max_vlm_calls: int | None = None
    max_concurrency: int = 4
    circuit_breaker_threshold: int = 3
    system_prompt: str = ""


@dataclass(frozen=True)
class TextGateConfig:
    enabled: bool = False
    required: bool = False
    forbid_all_text: bool = False
    min_text_conf: float = 0.50
    review_conf_low: float = 0.72
    edge_margin_px: int = 6
    detect_corner_watermark: bool = True
    corner_zone_frac: float = 0.22
    watermark_keywords: tuple[str, ...] = (
        "watermark",
        "shutterstock",
        "getty",
        "istock",
        "alamy",
        "dreamstime",
        "adobe stock",
        "sample",
        "preview",
    )
    max_text_area_pct: float = 15.0


@dataclass(frozen=True)
class BatchConsistencyGateConfig:
    enabled: bool = False
    required: bool = False
    min_batch_size: int = 3
    max_color_histogram_dist: float = 0.45
    min_color_outlier_dist: float = 0.15
    min_style_cosine: float = 0.78
    min_identity_cosine: float = 0.80
    max_composition_deviation: float = 0.35
    outlier_z_threshold: float = 2.5
    model_path: str = ""
    input_size: int = 224
    device: str = "auto"


@dataclass(frozen=True)
class PolicyConfig:
    name: str = "default"
    version: str = "2.0"
    description: str = ""
    mask_semantics: str = "foreground_lock"  # "foreground_lock" | "editable_region"
    resolution: ResolutionGateConfig = field(default_factory=ResolutionGateConfig)
    blur: BlurGateConfig = field(default_factory=BlurGateConfig)
    clipping: ClippingGateConfig = field(default_factory=ClippingGateConfig)
    flat_frame: FlatFrameGateConfig = field(default_factory=FlatFrameGateConfig)
    noise: NoiseGateConfig = field(default_factory=NoiseGateConfig)
    border_collage: BorderCollageGateConfig = field(default_factory=BorderCollageGateConfig)
    near_duplicate: NearDuplicateGateConfig = field(default_factory=NearDuplicateGateConfig)
    mask_lock: MaskLockGateConfig = field(default_factory=MaskLockGateConfig)
    edge_fringe: EdgeFringeGateConfig = field(default_factory=EdgeFringeGateConfig)
    windowed_ssim: WindowedSSIMConfig = field(default_factory=WindowedSSIMConfig)
    transparent_bg: TransparentBgGateConfig = field(default_factory=TransparentBgGateConfig)
    color_cast: ColorCastGateConfig = field(default_factory=ColorCastGateConfig)
    blockiness: BlockinessGateConfig = field(default_factory=BlockinessGateConfig)
    spectral_grid: SpectralGridGateConfig = field(default_factory=SpectralGridGateConfig)
    onnx_embedding: ONNXEmbeddingConfig = field(default_factory=ONNXEmbeddingConfig)
    face_identity: FaceIdentityGateConfig = field(default_factory=FaceIdentityGateConfig)
    text: TextGateConfig = field(default_factory=TextGateConfig)
    batch_consistency: BatchConsistencyGateConfig = field(default_factory=BatchConsistencyGateConfig)
    vlm_judge: VLMJudgeGateConfig = field(default_factory=VLMJudgeGateConfig)
    review_rules: dict[str, Any] = field(default_factory=dict)
    hard_gate_rules: dict[str, Any] = field(default_factory=dict)


_KNOWN_GATES = {
    "resolution",
    "blur",
    "clipping",
    "flat_frame",
    "noise",
    "border_collage",
    "near_duplicate",
    "mask_lock",
    "edge_fringe",
    "windowed_ssim",
    "transparent_bg",
    "color_cast",
    "blockiness",
    "spectral_grid",
    "onnx_embedding",
    "face_identity",
    "text",
    "batch_consistency",
    "vlm_judge",
}


def _check_mapping(val: Any, label: str) -> dict[str, Any]:
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise PolicyError(f"'{label}' must be a YAML mapping, got {type(val).__name__}")
    return val


def _check_unknown_keys(section: dict[str, Any], allowed: set[str], label: str) -> None:
    extra = set(section.keys()) - allowed
    if extra:
        raise PolicyError(f"Unknown keys in {label}: {sorted(extra)}")


def _as_bool(val: Any, label: str) -> bool:
    if isinstance(val, bool):
        return val
    raise PolicyError(f"'{label}' must be a boolean (true/false), got {val!r}")


def _as_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise PolicyError(f"'{label}' must be an integer, got {val!r}")
    return val


def _as_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PolicyError(f"'{label}' must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise PolicyError(f"'{label}' must be finite (no NaN/Inf), got {val!r}")
    return f


def _as_optional_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    return str(val)


def _parse_ratio_str(ratio: Any) -> float:
    if not isinstance(ratio, str):
        raise PolicyError(
            f"aspect_ratio must be a quoted string like '16:9', got {ratio!r}"
        )
    parts = ratio.split(":")
    if len(parts) != 2:
        raise PolicyError(f"Invalid aspect_ratio '{ratio}': expected 'W:H'")
    try:
        w, h = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise PolicyError(f"Invalid aspect_ratio '{ratio}'") from exc
    if not (math.isfinite(w) and math.isfinite(h)) or w <= 0 or h <= 0:
        raise PolicyError(f"aspect_ratio must be positive, got '{ratio}'")
    return w / h


_T = TypeVar("_T")


def _check_bounds(val: float | int | None, label: str, lo: float | None = None, hi: float | None = None, *, lo_exc: bool = False) -> None:
    if val is None:
        return
    if lo is not None and (val <= lo if lo_exc else val < lo):
        op = ">" if lo_exc else ">="
        raise PolicyError(f"{label} must be {op} {lo}")
    if hi is not None and val > hi:
        raise PolicyError(f"{label} must be within [{lo}, {hi}]" if lo is not None else f"{label} must be <= {hi}")


def _parse_gate_section(
    cls: type[_T],
    gates: dict[str, Any],
    section: str,
    *,
    choices: dict[str, set[str]] | None = None,
    bounds: dict[str, tuple[float | None, float | None] | tuple[float | None, float | None, bool]] | None = None,
    optional_parsers: dict[str, Callable[[Any, str], Any]] | None = None,
    custom_parsers: dict[str, Callable[[Any, str], Any]] | None = None,
    list_fields: set[str] | None = None,
    extra_check: Callable[[_T], None] | None = None,
) -> _T:
    raw = _check_mapping(gates.get(section), f"gates.{section}")
    default_obj = cls()
    allowed = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    _check_unknown_keys(raw, allowed, f"gates.{section}")

    choices = choices or {}
    bounds = bounds or {}
    optional_parsers = optional_parsers or {}
    custom_parsers = custom_parsers or {}
    list_fields = list_fields or set()
    kwargs: dict[str, Any] = {}

    for f in fields(cls):  # type: ignore[arg-type]
        name = f.name
        label = f"{section}.{name}"
        default_val = getattr(default_obj, name)
        val = raw.get(name, default_val)

        if name in custom_parsers:
            parsed = custom_parsers[name](val, label)
        elif name in optional_parsers:
            parsed = optional_parsers[name](val, label) if val is not None else None
        elif name in list_fields:
            if val is None:
                parsed = ()
            elif isinstance(val, (list, tuple)):
                parsed = tuple(str(x) for x in val)
            else:
                raise PolicyError(f"{label} must be a list of strings")
        elif isinstance(default_val, bool):
            parsed = _as_bool(val, label)
        elif isinstance(default_val, int):
            parsed = _as_int(val, label)
        elif isinstance(default_val, float):
            parsed = _as_float(val, label)
        elif isinstance(default_val, str):
            parsed = _as_optional_str(val, default_val)
            if name in choices:
                parsed = parsed.lower()
                if parsed not in choices[name]:
                    raise PolicyError(f"{label} must be one of {sorted(choices[name])}, got '{parsed}'")
        else:
            parsed = val

        if name in bounds:
            b = bounds[name]
            lo, hi = b[0], b[1]
            lo_exc = bool(b[2]) if len(b) > 2 else False
            _check_bounds(parsed, label, lo, hi, lo_exc=lo_exc)

        kwargs[name] = parsed

    cfg = cls(**kwargs)
    if extra_check is not None:
        extra_check(cfg)
    return cfg


def _parse_rgb_triplet(val: Any, label: str, *, positive: bool = False) -> tuple[float, float, float]:
    if not isinstance(val, (list, tuple)):
        raise PolicyError(f"{label} must be a 3-element sequence")
    vals = tuple(_as_float(v, label) for v in val)
    if len(vals) != 3 or (positive and any(v <= 0 for v in vals)):
        raise PolicyError(f"{label} must have 3 finite floats" + (" > 0" if positive else ""))
    return vals  # type: ignore[return-value]


def _check_ratio_opt(val: Any, _label: str) -> str:
    _parse_ratio_str(val)
    return str(val)


def _check_clipping(cfg: ClippingGateConfig) -> None:
    if not (0 <= cfg.shadow_threshold < cfg.highlight_threshold <= 255):
        raise PolicyError("clipping thresholds must satisfy 0 <= shadow < highlight <= 255")


def _check_near_dup(cfg: NearDuplicateGateConfig) -> None:
    if cfg.index_path and ".." in Path(cfg.index_path).parts:
        raise PolicyError(f"near_duplicate.index_path must not contain '..': {cfg.index_path}")


_LOCAL_HTTP_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
        "metadata.azure.internal",
        "metadata.tencentyun.com",
    }
)
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")


def is_blocked_ssrf_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP (including IPv4-mapped IPv6 or CGNAT metadata range) is non-public."""
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    check_ip = mapped if mapped is not None else ip_obj
    if isinstance(check_ip, ipaddress.IPv4Address) and check_ip in _CGNAT_NETWORK:
        return True
    return bool(
        check_ip.is_private
        or check_ip.is_loopback
        or check_ip.is_link_local
        or check_ip.is_reserved
        or check_ip.is_multicast
        or check_ip.is_unspecified
    )


def validate_vlm_base_url(url: str) -> str:
    """Validate VLM endpoint URL: allow public https:// or localhost http:// only (blocks SSRF/parser confusion/metadata)."""
    if any(ch in url for ch in ("\\", "\r", "\n", "\t", "\x00")) or any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise PolicyError(f"vlm_judge.base_url contains disallowed backslash or control characters: '{url!r}'")
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return ""
    if any(ch.isspace() for ch in cleaned):
        raise PolicyError(f"vlm_judge.base_url must not contain whitespace: '{url}'")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.username or parsed.password:
        raise PolicyError(f"vlm_judge.base_url must not contain userinfo credentials: '{url}'")
    if parsed.query or parsed.fragment or parsed.params:
        raise PolicyError(f"vlm_judge.base_url must not contain query, params, or fragment: '{url}'")
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if host in _BLOCKED_METADATA_HOSTS:
        raise PolicyError(f"vlm_judge.base_url cannot target cloud metadata host '{host}'")
    if scheme == "http":
        if host in _LOCAL_HTTP_HOSTS:
            return cleaned
        raise PolicyError(
            f"vlm_judge.base_url must use https:// (or http://localhost / http://127.0.0.1), got '{url}'"
        )
    if scheme == "https" and host:
        try:
            ip_obj = ipaddress.ip_address(host)
        except ValueError:
            ip_obj = None
        if ip_obj is not None and is_blocked_ssrf_ip(ip_obj):
            raise PolicyError(
                f"vlm_judge.base_url https:// cannot target private/loopback/link-local/CGNAT IP '{host}'"
            )
        return cleaned
    raise PolicyError(
        f"vlm_judge.base_url must use https:// (or http://localhost / http://127.0.0.1), got '{url}'"
    )


def _check_vlm_judge(cfg: VLMJudgeGateConfig) -> None:
    if cfg.base_url:
        validate_vlm_base_url(cfg.base_url)
    if cfg.enabled and cfg.check_mode == "custom" and not cfg.system_prompt.strip():
        raise PolicyError(
            "vlm_judge.check_mode='custom' requires a non-empty vlm_judge.system_prompt"
        )


def _check_face_identity(cfg: FaceIdentityGateConfig) -> None:
    if cfg.clone_review_cosine > cfg.clone_reject_cosine:
        raise PolicyError(
            f"face_identity.clone_review_cosine ({cfg.clone_review_cosine}) cannot exceed "
            f"clone_reject_cosine ({cfg.clone_reject_cosine})"
        )
    if cfg.cast_reject_cosine > cfg.cast_review_cosine:
        raise PolicyError(
            f"face_identity.cast_reject_cosine ({cfg.cast_reject_cosine}) cannot exceed "
            f"cast_review_cosine ({cfg.cast_review_cosine})"
        )
    for field_name, val in (
        ("detector_model_path", cfg.detector_model_path),
        ("recognizer_model_path", cfg.recognizer_model_path),
    ):
        if val and ".." in Path(val).parts:
            raise PolicyError(f"face_identity.{field_name} must not contain '..': {val}")


def _parse_policy_dict(raw: Any) -> PolicyConfig:
    root = _check_mapping(raw, "policy root")
    if not root:
        raise PolicyError("Policy YAML is empty")
    _check_unknown_keys(
        root,
        {"name", "version", "description", "mask_semantics", "gates", "review_rules", "hard_gate_rules"},
        "policy root",
    )

    mask_sem = _as_optional_str(root.get("mask_semantics"), "foreground_lock").lower()
    if mask_sem not in {"foreground_lock", "editable_region"}:
        raise PolicyError(f"mask_semantics must be 'foreground_lock' or 'editable_region', got '{mask_sem}'")

    gates = _check_mapping(root.get("gates", {}), "gates")
    _check_unknown_keys(gates, _KNOWN_GATES, "gates")

    res_cfg = _parse_gate_section(
        ResolutionGateConfig, gates, "resolution",
        optional_parsers={"aspect_ratio": _check_ratio_opt},
        bounds={"min_width": (1, None), "min_height": (1, None), "aspect_tolerance": (0.0, None)},
    )
    blur_cfg = _parse_gate_section(
        BlurGateConfig, gates, "blur",
        choices={"scope": {"full", "locked_only"}},
        optional_parsers={"normalize_size": _as_int},
        bounds={"min_laplacian_var": (0.0, None), "normalize_size": (32, None)},
    )
    clip_cfg = _parse_gate_section(
        ClippingGateConfig, gates, "clipping",
        choices={"scope": {"full", "locked_only"}},
        bounds={"max_highlight_pct": (0.0, 100.0), "max_shadow_pct": (0.0, 100.0)},
        extra_check=_check_clipping,
    )
    flat_cfg = _parse_gate_section(
        FlatFrameGateConfig, gates, "flat_frame",
        bounds={"min_luma_std": (0.0, None), "min_dynamic_range": (0.0, 255.0)},
    )
    bc_cfg = _parse_gate_section(
        BorderCollageGateConfig, gates, "border_collage",
        bounds={"max_border_pct": (0.0, 45.0), "border_std_threshold": (0.0, None), "min_inner_step": (0.0, None), "seam_jump_threshold": (0.0, None)},
    )
    noise_cfg = _parse_gate_section(
        NoiseGateConfig, gates, "noise",
        bounds={"max_noise_sigma": (0.0, None, True), "patch_percentile": (0.0, 100.0)},
    )
    dup_cfg = _parse_gate_section(
        NearDuplicateGateConfig, gates, "near_duplicate",
        optional_parsers={"ssim_verify_threshold": _as_float, "embedding_verify_threshold": _as_float},
        list_fields={"whitelist_patterns"},
        bounds={"max_hamming_distance": (0, 64), "max_phash_distance": (0, 64), "ssim_verify_threshold": (-1.0, 1.0), "embedding_verify_threshold": (-1.0, 1.0)},
        extra_check=_check_near_dup,
    )
    mask_cfg = _parse_gate_section(
        MaskLockGateConfig, gates, "mask_lock",
        bounds={"max_outside_diff_pct": (0.0, 100.0), "pixel_tolerance": (0, 255), "interior_erode_px": (0, 16)},
    )
    fringe_cfg = _parse_gate_section(
        EdgeFringeGateConfig, gates, "edge_fringe",
        bounds={"ring_width": (1, 16), "max_fringe_pct": (0.0, 100.0), "luma_spike_threshold": (0.0, None), "min_fringe_luma": (0.0, 255.0), "max_dark_fringe_luma": (0.0, 255.0)},
    )
    def _check_ssim(cfg: WindowedSSIMConfig) -> None:
        if cfg.min_window_ssim > cfg.min_mean_ssim:
            raise PolicyError(
                f"windowed_ssim.min_window_ssim ({cfg.min_window_ssim}) cannot exceed min_mean_ssim ({cfg.min_mean_ssim})"
            )

    ssim_cfg = _parse_gate_section(
        WindowedSSIMConfig, gates, "windowed_ssim",
        bounds={"window_size": (8, None), "min_mean_ssim": (-1.0, 1.0), "min_window_ssim": (-1.0, 1.0)},
        extra_check=_check_ssim,
    )
    tbg_cfg = _parse_gate_section(
        TransparentBgGateConfig, gates, "transparent_bg",
        bounds={"max_transparent_pct": (0.0, 100.0), "min_opaque_pct": (0.0, 100.0), "max_semi_transparent_pct": (0.0, 100.0)},
    )
    cc_cfg = _parse_gate_section(
        ColorCastGateConfig, gates, "color_cast",
        bounds={"max_channel_imbalance": (0.0, None), "min_channel_std": (0.0, None)},
    )
    blk_cfg = _parse_gate_section(
        BlockinessGateConfig, gates, "blockiness",
        bounds={"max_blockiness_ratio": (1.0, None, True), "min_boundary_diff": (0.0, None)},
    )
    spec_cfg = _parse_gate_section(
        SpectralGridGateConfig, gates, "spectral_grid",
        bounds={"max_peak_zscore": (1.0, None), "analysis_size": (64, 1024)},
    )
    def _check_model_path_no_traversal(raw_path: str | None, label: str) -> None:
        if raw_path and ".." in Path(raw_path).parts:
            raise PolicyError(f"{label} must not contain '..' path traversal: {raw_path}")

    def _check_onnx_embedding(cfg: ONNXEmbeddingConfig) -> None:
        _check_model_path_no_traversal(cfg.model_path, "onnx_embedding.model_path")

    onnx_cfg = _parse_gate_section(
        ONNXEmbeddingConfig, gates, "onnx_embedding",
        choices={"input_layout": {"auto", "nchw", "nhwc"}, "color_order": {"rgb", "bgr"}, "resize_mode": {"center_crop", "stretch"}, "pooling": {"cls", "mean"}, "device": {"auto", "cpu", "cuda", "dml"}},
        custom_parsers={"mean": lambda v, lbl: _parse_rgb_triplet(v, lbl, positive=False), "std": lambda v, lbl: _parse_rgb_triplet(v, lbl, positive=True)},
        bounds={"input_size": (8, None), "output_index": (0, None), "min_cosine": (-1.0, 1.0)},
        extra_check=_check_onnx_embedding,
    )
    if dup_cfg.enabled and dup_cfg.embedding_verify_threshold is not None and not onnx_cfg.enabled:
        raise PolicyError(
            "near_duplicate.embedding_verify_threshold requires gates.onnx_embedding.enabled=true"
        )
    face_cfg = _parse_gate_section(
        FaceIdentityGateConfig, gates, "face_identity",
        choices={
            "detector_arch": {"auto", "scrfd", "ultraface", "xyxy_score"},
            "device": {"auto", "cpu", "cuda", "dml"},
            "detector_color_order": {"rgb", "bgr"},
            "color_order": {"rgb", "bgr"},
        },
        optional_parsers={
            "detector_mean": lambda v, lbl: _parse_rgb_triplet(v, lbl, positive=False),
            "detector_std": lambda v, lbl: _parse_rgb_triplet(v, lbl, positive=True),
        },
        custom_parsers={
            "mean": lambda v, lbl: _parse_rgb_triplet(v, lbl, positive=False),
            "std": lambda v, lbl: _parse_rgb_triplet(v, lbl, positive=True),
        },
        bounds={
            "detector_input_size": (32, None),
            "recognizer_input_size": (16, None),
            "min_det_score": (0.0, 1.0),
            "min_face_px": (8, None),
            "nms_iou_threshold": (0.0, 1.0, True),
            "max_faces": (1, None),
            "clone_review_cosine": (0.0, 1.0),
            "clone_reject_cosine": (0.0, 1.0),
            "cast_reject_cosine": (0.0, 1.0),
            "cast_review_cosine": (0.0, 1.0),
        },
        extra_check=_check_face_identity,
    )
    def _check_text(cfg: TextGateConfig) -> None:
        if cfg.min_text_conf > cfg.review_conf_low:
            raise PolicyError(
                f"text.min_text_conf ({cfg.min_text_conf}) cannot exceed review_conf_low ({cfg.review_conf_low})"
            )

    txt_cfg = _parse_gate_section(
        TextGateConfig, gates, "text",
        list_fields={"watermark_keywords"},
        bounds={"min_text_conf": (0.0, 1.0), "review_conf_low": (0.0, 1.0), "edge_margin_px": (0, None), "corner_zone_frac": (0.0, 0.5, True), "max_text_area_pct": (0.0, 100.0)},
        extra_check=_check_text,
    )
    def _check_batch_consistency(cfg: BatchConsistencyGateConfig) -> None:
        _check_model_path_no_traversal(cfg.model_path, "batch_consistency.model_path")

    batch_cons_cfg = _parse_gate_section(
        BatchConsistencyGateConfig, gates, "batch_consistency",
        choices={"device": {"auto", "cpu", "cuda", "dml"}},
        bounds={"min_batch_size": (2, None), "input_size": (16, None), "max_color_histogram_dist": (0.0, None), "min_color_outlier_dist": (0.0, None), "min_style_cosine": (-1.0, 1.0), "min_identity_cosine": (-1.0, 1.0), "max_composition_deviation": (0.0, None), "outlier_z_threshold": (0.0, None, True)},
        extra_check=_check_batch_consistency,
    )
    vlm_cfg = _parse_gate_section(
        VLMJudgeGateConfig,
        gates,
        "vlm_judge",
        choices={
            "provider": {"none", "openai_compat", "gemini"},
            "check_mode": {"text_logic", "physical_logic", "text_and_physics", "custom"},
            "physics_profile": {"photorealistic", "product", "stylized"},
        },
        optional_parsers={"max_vlm_calls": _as_int},
        bounds={
            "timeout_s": (0.0, None, True),
            "max_image_px": (128, None),
            "min_reject_confidence": (0.0, 1.0),
            "max_retries": (0, 5),
            "max_vlm_calls": (1, None),
            "max_concurrency": (1, 64),
            "circuit_breaker_threshold": (0, 100),
        },
        extra_check=_check_vlm_judge,
    )

    review_rules_raw = _check_mapping(root.get("review_rules"), "review_rules")
    _check_unknown_keys(review_rules_raw, {"composition_deviation_to_review"}, "review_rules")
    review_rules = {k: _as_bool(v, f"review_rules.{k}") for k, v in review_rules_raw.items()}

    hard_gate_rules_raw = _check_mapping(root.get("hard_gate_rules"), "hard_gate_rules")
    _check_unknown_keys(hard_gate_rules_raw, {"forbid_corner_watermarks", "require_watermark_free", "require_batch_color_coherence"}, "hard_gate_rules")
    hard_gate_rules = {k: _as_bool(v, f"hard_gate_rules.{k}") for k, v in hard_gate_rules_raw.items()}

    return PolicyConfig(
        name=_as_optional_str(root.get("name"), "default"),
        version=_as_optional_str(root.get("version"), "2.0"),
        description=_as_optional_str(root.get("description"), ""),
        mask_semantics=mask_sem,
        resolution=res_cfg, blur=blur_cfg, clipping=clip_cfg, flat_frame=flat_cfg,
        noise=noise_cfg, border_collage=bc_cfg, near_duplicate=dup_cfg, mask_lock=mask_cfg,
        edge_fringe=fringe_cfg, windowed_ssim=ssim_cfg, transparent_bg=tbg_cfg,
        color_cast=cc_cfg, blockiness=blk_cfg, spectral_grid=spec_cfg,
        onnx_embedding=onnx_cfg, face_identity=face_cfg, text=txt_cfg,
        batch_consistency=batch_cons_cfg, vlm_judge=vlm_cfg,
        review_rules=review_rules, hard_gate_rules=hard_gate_rules,
    )


def load_policy_text(text: str, source_label: str = "<inline>") -> PolicyConfig:
    """Parse and validate a YAML policy from a text string."""
    encoded_len = len(text.encode("utf-8"))
    if encoded_len > _MAX_POLICY_BYTES:
        raise PolicyError(
            f"YAML policy {source_label} exceeds maximum size ({encoded_len} > {_MAX_POLICY_BYTES} bytes)"
        )
    try:
        raw = yaml.load(text, Loader=_NoAliasSafeLoader)
    except yaml.YAMLError as exc:
        raise PolicyError(f"Failed to parse YAML policy {source_label}: {exc}") from exc
    return _parse_policy_dict(raw)


def load_policy(path: str | Path) -> PolicyConfig:
    """Load and validate an Imageseal YAML policy file."""
    p = Path(path)
    try:
        check_no_symlink_in_path(p)
    except PathSecurityError as exc:
        raise PolicyError(f"Unsafe policy path {p}: {exc}") from exc
    if not p.is_file():
        raise PolicyError(f"Policy file not found: {p}")
    file_size = p.stat().st_size
    if file_size > _MAX_POLICY_BYTES:
        raise PolicyError(
            f"Policy file {p} exceeds maximum size ({file_size} > {_MAX_POLICY_BYTES} bytes)"
        )
    return load_policy_text(p.read_text(encoding="utf-8"), source_label=str(p))


def _bundled_preset_resources() -> dict[str, Any]:
    presets: dict[str, Any] = {}
    try:
        pkg = ir.files("imageseal.presets")
        for item in sorted(pkg.iterdir(), key=lambda x: x.name):
            if item.is_file() and item.name.endswith(".yaml"):
                presets[item.name[:-5]] = item
    except (ModuleNotFoundError, FileNotFoundError):
        pass
    return presets


def list_presets() -> dict[str, dict[str, Any]]:
    """List bundled QA policy presets with their descriptions and enabled gates."""
    out: dict[str, dict[str, Any]] = {}
    for name, res in _bundled_preset_resources().items():
        cfg = load_policy_text(res.read_text(encoding="utf-8"), source_label=f"preset:{name}")
        enabled_gates = [g for g in sorted(_KNOWN_GATES) if getattr(cfg, g).enabled]
        out[name] = {
            "description": cfg.description,
            "mask_semantics": cfg.mask_semantics,
            "enabled_gates": enabled_gates,
        }
    return out


def get_preset_text(name: str) -> str:
    """Return the raw YAML source of a bundled preset."""
    presets = _bundled_preset_resources()
    if name not in presets:
        raise PolicyError(f"Built-in preset not found: {name}")
    return str(presets[name].read_text(encoding="utf-8"))


def load_preset(name: str) -> PolicyConfig:
    """Load and validate a bundled QA policy preset by name."""
    return load_policy_text(get_preset_text(name), source_label=f"preset:{name}")
