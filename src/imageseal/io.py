"""Safe image I/O: EXIF transpose, optional HEIC decode, ICC-to-sRGB normalization, path/bomb guards, and Alpha Masks."""

from __future__ import annotations

import io
import os
import stat
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from PIL import ImageCms

    _CMS_AVAILABLE = True
except ImportError:
    ImageCms = None  # type: ignore[assignment]
    _CMS_AVAILABLE = False

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False

SUPPORTED_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
)

DEFAULT_MAX_IMAGE_PIXELS = 178_956_970
DEFAULT_MAX_IMAGE_BYTES = 100 * 1024 * 1024  # 100 MiB file-size cap before decoding
_ALLOWED_PIL_FORMATS: tuple[str, ...] = (
    ("PNG", "JPEG", "WEBP", "BMP", "TIFF", "HEIF")
    if HEIF_AVAILABLE
    else ("PNG", "JPEG", "WEBP", "BMP", "TIFF")
)


_DARWIN_OS_ROOT_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})


def check_no_symlink_in_path(path: Path) -> None:
    """Reject '..' components, direct symlinks, and any symlink ancestor directory."""
    if ".." in path.parts:
        raise PathSecurityError(f"Path traversal ('..') is not allowed: {path}")
    cur = Path(path.anchor) if path.is_absolute() else Path(".")
    parts = path.parts[1:] if path.is_absolute() else path.parts
    for idx, part in enumerate(parts):
        cur = cur / part
        if cur.is_symlink():
            if (
                sys.platform == "darwin"
                and idx == 0
                and idx < len(parts) - 1
                and str(cur) in _DARWIN_OS_ROOT_SYMLINKS
            ):
                continue
            raise PathSecurityError(f"Symlink component is not allowed: {cur}")


def _open_regular_file_checked(
    p: Path,
    *,
    allow_symlinks: bool,
    max_file_bytes: int | None,
    label: str = "Image",
) -> BinaryIO:
    """Atomically open a regular file with O_NOFOLLOW/O_NONBLOCK and fstat() checks to prevent TOCTOU."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if not allow_symlinks and hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(p, flags)
    except OSError as exc:
        if not allow_symlinks and getattr(exc, "errno", None) == getattr(os, "ELOOP", 40):
            raise PathSecurityError(f"Symlink input is not allowed: {p}") from exc
        if getattr(exc, "errno", None) in (6, 21):  # ENXIO (FIFO no writer) / EISDIR
            raise ImageDecodeError(f"{label} path is not a regular file (FIFO/device/dir blocked): {p}") from exc
        raise ImageDecodeError(f"{label} file not found or unreadable: {p}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ImageDecodeError(f"{label} path is not a regular file (FIFO/device/dir blocked): {p}")
        if max_file_bytes is not None and st.st_size > max_file_bytes:
            raise ImageDecodeError(
                f"{label} {p.name} size {st.st_size} bytes exceeds safety limit {max_file_bytes} bytes."
            )
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise

_DECODE_EXCEPTIONS = (
    UnidentifiedImageError,
    Image.DecompressionBombError,
    OSError,
    ValueError,
    SyntaxError,
    RuntimeError,
    TypeError,
)


class ImageDecodeError(RuntimeError):
    """Raised when an image cannot be decoded or normalized."""


class PathSecurityError(ImageDecodeError):
    """Raised when an input path violates symlink or base_dir confinement guards."""


class SizeMismatchError(ValueError):
    """Raised when candidate/reference/mask dimensions do not match."""


@dataclass(frozen=True)
class LoadedImage:
    path: Path
    rgb: np.ndarray  # shape (H, W, 3), dtype uint8
    width: int
    height: int
    icc_converted: bool
    fmt: str
    alpha: np.ndarray | None = None  # optional shape (H, W), dtype uint8
    icc_status: Literal["converted", "none", "cms_unavailable", "error"] = "none"
    nan_pixel_count: int = 0


_SRGB_PROFILE_CACHE: Any = None
_SRGB_PROFILE_LOCK = threading.Lock()


def validate_safe_path(
    path: str | Path,
    *,
    base_dir: Path | None = None,
    allow_symlinks: bool = True,
) -> Path:
    """Validate file path against symlink (including parent-directory symlinks) & directory-traversal hazards."""
    p = Path(path)
    if not allow_symlinks:
        if p.is_symlink():
            raise PathSecurityError(f"Symlink input is not allowed: {p}")
        base_res = base_dir.resolve() if base_dir is not None else None
        base_abs = os.path.normpath(os.path.abspath(str(base_dir))) if base_dir is not None else None
        cur = p.parent
        while True:
            if base_abs is not None and os.path.normpath(os.path.abspath(str(cur))) == base_abs:
                break
            if not cur.is_symlink() and base_res is not None:
                try:
                    if cur.resolve() == base_res:
                        break
                except OSError:
                    pass
            if cur.is_symlink():
                if not (sys.platform == "darwin" and str(cur) in _DARWIN_OS_ROOT_SYMLINKS):
                    raise PathSecurityError(f"Symlink parent directory is not allowed: {cur}")
            if cur.parent == cur:
                break
            cur = cur.parent
    if base_dir is not None:
        base_res = base_dir.resolve()
        try:
            p.resolve().relative_to(base_res)
        except ValueError as exc:
            raise PathSecurityError(
                f"Path '{p}' escapes allowed base directory '{base_dir}'."
            ) from exc
    return p


def _get_srgb_profile() -> Any:
    global _SRGB_PROFILE_CACHE
    if not _CMS_AVAILABLE or ImageCms is None:
        return None
    if _SRGB_PROFILE_CACHE is None:
        with _SRGB_PROFILE_LOCK:
            if _SRGB_PROFILE_CACHE is None:
                _SRGB_PROFILE_CACHE = ImageCms.createProfile("sRGB")
    return _SRGB_PROFILE_CACHE


def _normalize_high_bit_depth(img: Image.Image) -> tuple[Image.Image, int]:
    """Scale 16-bit/32-bit/float grayscale images cleanly to 8-bit and return (image, nan_pixel_count)."""
    mode = img.mode
    if mode.startswith("I;16S"):
        arr16s = np.asarray(img, dtype=np.int16)
        u8 = np.clip(np.round((arr16s.astype(np.float64) + 32768.0) * 255.0 / 65535.0), 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="L"), 0
    if mode.startswith("I;16"):
        arr16 = np.asarray(img, dtype=np.uint16)
        return Image.fromarray((arr16 >> 8).astype(np.uint8), mode="L"), 0
    if mode == "I":
        arr32 = np.asarray(img, dtype=np.int32)
        hi = int(arr32.max()) if arr32.size else 255
        if hi > 255:
            scale = 65535.0 if hi <= 65535 else float(hi)
            u8 = np.clip(np.round(arr32.astype(np.float64) * 255.0 / scale), 0, 255).astype(np.uint8)
        else:
            u8 = np.clip(arr32, 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="L"), 0
    if mode == "F":
        arrf = np.asarray(img, dtype=np.float32)
        nan_count = int(np.count_nonzero(~np.isfinite(arrf)))
        arrf = np.nan_to_num(arrf, nan=0.0, posinf=1.0, neginf=0.0)
        hi_f = float(arrf.max()) if arrf.size else 1.0
        lo_f = float(arrf.min()) if arrf.size else 0.0
        if hi_f <= 1.0 + 1e-6 and lo_f >= -1e-6:
            u8 = np.clip(np.round(arrf * 255.0), 0, 255).astype(np.uint8)
        elif hi_f > 255.0 or (hi_f > 1.0 and hi_f <= 16.0):
            span = max(hi_f - min(lo_f, 0.0), 1e-6)
            u8 = np.clip(np.round((arrf - min(lo_f, 0.0)) * 255.0 / span), 0, 255).astype(np.uint8)
        else:
            u8 = np.clip(np.round(arrf), 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="L"), nan_count
    return img, 0


def _convert_to_srgb_rgb(
    img: Image.Image, icc_bytes: bytes | None
) -> tuple[Image.Image, bool, Literal["converted", "none", "cms_unavailable", "error"], np.ndarray | None, int]:
    """Convert image to sRGB RGB, preserving optional alpha channel and explicit ICC status."""
    icc_converted = False
    icc_status: Literal["converted", "none", "cms_unavailable", "error"] = "none"

    work, nan_count = _normalize_high_bit_depth(img)

    if work.mode == "P":
        work = work.convert("RGBA" if "transparency" in work.info else "RGB")
    elif work.mode == "PA":
        work = work.convert("RGBA")

    alpha_band = None
    alpha_arr: np.ndarray | None = None
    if work.mode in {"RGBA", "LA"}:
        alpha_band = work.getchannel("A")
        alpha_arr = np.asarray(alpha_band, dtype=np.uint8)
        work = work.convert("RGB" if work.mode == "RGBA" else "L")

    srgb_profile = _get_srgb_profile()
    if icc_bytes:
        if srgb_profile is None or ImageCms is None:
            icc_status = "cms_unavailable"
        elif work.mode in {"RGB", "CMYK", "L"}:
            try:
                src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
                converted = ImageCms.profileToProfile(
                    work,
                    src_profile,
                    srgb_profile,
                    outputMode="RGB",
                )
                if converted is not None:
                    work = converted
                    icc_converted = True
                    icc_status = "converted"
            except ImageCms.PyCMSError:
                icc_converted = False
                icc_status = "error"

    if work.mode != "RGB":
        work = work.convert("RGB")

    if alpha_band is not None:
        bg = Image.new("RGB", work.size, (128, 128, 128))
        bg.paste(work, mask=alpha_band)
        work = bg

    return work, icc_converted, icc_status, alpha_arr, nan_count


def load_image_srgb(
    path: str | Path,
    *,
    base_dir: Path | None = None,
    allow_symlinks: bool = True,
    max_pixels: int | None = DEFAULT_MAX_IMAGE_PIXELS,
    max_file_bytes: int | None = DEFAULT_MAX_IMAGE_BYTES,
) -> LoadedImage:
    """Decode an image, apply EXIF orientation, and convert embedded ICC to sRGB."""
    p = validate_safe_path(path, base_dir=base_dir, allow_symlinks=allow_symlinks)
    ext = p.suffix.lower()
    if ext in {".heic", ".heif"} and not HEIF_AVAILABLE:
        raise ImageDecodeError(
            f"Cannot decode {p.name}: install optional dependency 'pillow-heif' for HEIC/HEIF support."
        )

    with _open_regular_file_checked(
        p, allow_symlinks=allow_symlinks, max_file_bytes=max_file_bytes, label="Image"
    ) as fh:
        try:
            with Image.open(fh, formats=_ALLOWED_PIL_FORMATS) as raw_img:
                w0, h0 = raw_img.size
                if max_pixels is not None and (w0 * h0) > max_pixels:
                    raise ImageDecodeError(
                        f"Image {p.name} pixel count {w0 * h0} exceeds safety limit {max_pixels} (decompression bomb guard)."
                    )
                fmt = (raw_img.format or ext.lstrip(".") or "UNKNOWN").upper()
                icc_bytes = raw_img.info.get("icc_profile")
                transposed = ImageOps.exif_transpose(raw_img) or raw_img
                rgb_img, icc_converted, icc_status, alpha_arr, nan_count = _convert_to_srgb_rgb(
                    transposed, icc_bytes
                )
                arr = np.asarray(rgb_img, dtype=np.uint8)
        except _DECODE_EXCEPTIONS as exc:
            raise ImageDecodeError(f"Failed to decode image {p.name}: {exc}") from exc

    h, w = arr.shape[:2]
    return LoadedImage(
        path=p,
        rgb=arr,
        width=w,
        height=h,
        icc_converted=icc_converted,
        fmt=fmt,
        alpha=alpha_arr,
        icc_status=icc_status,
        nan_pixel_count=nan_count,
    )


def load_alpha_mask(
    path: str | Path,
    expected_size: tuple[int, int] | None = None,
    semantics: str = "foreground_lock",
    *,
    base_dir: Path | None = None,
    allow_symlinks: bool = True,
    max_pixels: int | None = DEFAULT_MAX_IMAGE_PIXELS,
    max_file_bytes: int | None = DEFAULT_MAX_IMAGE_BYTES,
) -> np.ndarray:
    """Load an arbitrary-shape mask and return boolean `editable_mask` (True=editable, False=locked)."""
    p = validate_safe_path(path, base_dir=base_dir, allow_symlinks=allow_symlinks)
    with _open_regular_file_checked(
        p, allow_symlinks=allow_symlinks, max_file_bytes=max_file_bytes, label="Mask"
    ) as fh:
        try:
            with Image.open(fh, formats=_ALLOWED_PIL_FORMATS) as raw_mask:
                w0, h0 = raw_mask.size
                if max_pixels is not None and (w0 * h0) > max_pixels:
                    raise ImageDecodeError(
                        f"Mask {p.name} pixel count {w0 * h0} exceeds safety limit {max_pixels}."
                    )
                raw_mask = ImageOps.exif_transpose(raw_mask) or raw_mask
                if raw_mask.mode == "P" and "transparency" in raw_mask.info:
                    raw_mask = raw_mask.convert("RGBA")
                elif raw_mask.mode == "PA":
                    raw_mask = raw_mask.convert("RGBA")

                if raw_mask.mode.startswith("I;16S"):
                    arr16s = np.asarray(raw_mask, dtype=np.int16)
                    high = arr16s >= 0
                elif raw_mask.mode.startswith("I;16"):
                    arr16 = np.asarray(raw_mask, dtype=np.uint16)
                    high = arr16 > 32767
                elif raw_mask.mode in {"I", "F"}:
                    norm_img, _ = _normalize_high_bit_depth(raw_mask)
                    luma_arr = np.asarray(norm_img, dtype=np.uint8)
                    high = luma_arr > 127
                elif "A" in raw_mask.getbands():
                    alpha_arr = np.asarray(raw_mask.getchannel("A"), dtype=np.uint8)
                    a_min, a_max = int(alpha_arr.min()), int(alpha_arr.max())
                    if a_min == 255 and a_max == 255:
                        luma_arr = np.asarray(raw_mask.convert("L"), dtype=np.uint8)
                        high = luma_arr > 127
                    else:
                        high = alpha_arr > 127
                else:
                    luma_arr = np.asarray(raw_mask.convert("L"), dtype=np.uint8)
                    high = luma_arr > 127
        except _DECODE_EXCEPTIONS as exc:
            raise ImageDecodeError(f"Failed to decode mask {p.name}: {exc}") from exc

    h, w = high.shape[:2]
    if expected_size is not None and (w, h) != expected_size:
        raise SizeMismatchError(
            f"Mask size {(w, h)} does not match expected image size {expected_size}"
        )

    if semantics == "editable_region":
        return high
    return ~high


def atomic_write_text(path: Path, content: str, *, fsync: bool = True) -> None:
    """Crash-safe atomic UTF-8 write via temp file -> optional fsync -> 0644 -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
