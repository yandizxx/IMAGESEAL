"""L2 pluggable ONNX image/aligned-face embedding gate (CLIP / DINOv2 / pre-aligned ArcFace or SFace)."""

from __future__ import annotations

import hashlib
import math
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from PIL import Image

from imageseal.gates_l1 import GateResult
from imageseal.io import LoadedImage, PathSecurityError, check_no_symlink_in_path, validate_safe_path
from imageseal.policy import ONNXEmbeddingConfig

ort: Any = None
try:
    import onnxruntime as ort

    ORT_AVAILABLE = True
except ImportError:
    ORT_AVAILABLE = False

_MAX_REF_CACHE_ENTRIES = 256
_MAX_SESSION_CACHE_ENTRIES = 4
_SESSION_CACHE: OrderedDict[tuple[str, int, int, tuple[str, ...]], Any] = OrderedDict()
_SESSION_LOCK = threading.Lock()


def clear_model_cache() -> None:
    """Release all cached process-level ONNX Runtime InferenceSessions."""
    with _SESSION_LOCK:
        _SESSION_CACHE.clear()


def resolve_ort_providers(
    device: str = "auto", available_providers: Sequence[str] | None = None
) -> list[str]:
    """Select platform-supported ONNX Runtime execution providers (CUDA -> DirectML -> CPU)."""
    if available_providers is None:
        if not ORT_AVAILABLE or ort is None:
            return []
        avail = list(ort.get_available_providers())
    else:
        avail = list(available_providers)

    dev = device.lower()
    if dev == "cpu":
        return ["CPUExecutionProvider"] if "CPUExecutionProvider" in avail else []
    if dev == "cuda":
        if "CUDAExecutionProvider" not in avail:
            return []
        return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
    if dev == "dml":
        if "DmlExecutionProvider" not in avail:
            return []
        return [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in avail]
    preferred = ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
    return [p for p in preferred if p in avail]


def _get_or_create_session(model_path: str, providers: tuple[str, ...]) -> tuple[Any, str]:
    """Load or reuse an ONNX Runtime InferenceSession from the process-level LRU cache."""
    if not ORT_AVAILABLE or ort is None:
        raise ImportError("onnxruntime is not installed")
    raw_mp = Path(model_path)
    check_no_symlink_in_path(raw_mp)
    validate_safe_path(raw_mp, base_dir=raw_mp.parent, allow_symlinks=False)
    mp = raw_mp.resolve()
    st = mp.stat()
    key = (str(mp), st.st_mtime_ns, st.st_size, tuple(providers))
    with _SESSION_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            _SESSION_CACHE.move_to_end(key)
            active = cached.get_providers()[0] if cached.get_providers() else "unknown"
            return cached, active
    sess = ort.InferenceSession(str(mp), providers=list(providers))
    with _SESSION_LOCK:
        _SESSION_CACHE[key] = sess
        while len(_SESSION_CACHE) > _MAX_SESSION_CACHE_ENTRIES:
            _SESSION_CACHE.popitem(last=False)
    active = sess.get_providers()[0] if sess.get_providers() else "unknown"
    return sess, active


class ONNXEmbeddingGate:
    """Runs any local NCHW or NHWC float32/float16 ONNX image encoder and compares L2-normalized cosine similarity.

    Note: This gate encodes the provided image directly (with aspect-preserving center_crop or stretch).
    For face recognition models (ArcFace / OpenCV SFace), pass pre-cropped and aligned face images.
    """

    def __init__(self, cfg: ONNXEmbeddingConfig) -> None:
        self.cfg = cfg
        self._session = None
        self._input_name: str | None = None
        self._input_dtype: np.dtype = np.dtype(np.float32)
        self._layout: Literal["nchw", "nhwc"] = "nchw"
        self._input_hw: tuple[int, int] = (cfg.input_size, cfg.input_size)
        self._active_provider: str = "none"
        self._load_error: str | None = None
        self._ref_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._ref_lock = threading.Lock()

        if not cfg.enabled:
            return
        if not ORT_AVAILABLE:
            self._load_error = (
                "onnxruntime is not installed (install optional extra 'imageseal[onnx]' or 'onnxruntime-gpu')"
            )
            return
        model_p = Path(cfg.model_path) if cfg.model_path else None
        if model_p is None:
            self._load_error = "ONNX model file not found: <empty>"
            return
        try:
            check_no_symlink_in_path(model_p)
            validate_safe_path(model_p, base_dir=model_p.parent, allow_symlinks=False)
        except PathSecurityError as exc:
            self._load_error = f"Unsafe ONNX model path: {exc}"
            return
        if not model_p.is_file():
            self._load_error = f"ONNX model file not found: {cfg.model_path}"
            return
        providers = resolve_ort_providers(cfg.device)
        if not providers:
            avail = list(ort.get_available_providers()) if ort is not None else []
            self._load_error = (
                f"Requested ONNX device '{cfg.device}' is unavailable on this host "
                f"(available providers: {avail})"
            )
            return
        try:
            self._session, self._active_provider = _get_or_create_session(str(model_p), tuple(providers))
            inp_meta = self._session.get_inputs()[0]
            self._input_name = inp_meta.name
            if getattr(inp_meta, "type", "") == "tensor(float16)":
                self._input_dtype = np.dtype(np.float16)
            self._layout, self._input_hw = self._resolve_layout_and_hw(inp_meta.shape)
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            self._load_error = f"Failed to initialize ONNX session: {exc}"

    def _resolve_layout_and_hw(
        self, shape: list | tuple
    ) -> tuple[Literal["nchw", "nhwc"], tuple[int, int]]:
        explicit = self.cfg.input_layout.lower()
        h_size = self.cfg.input_size
        w_size = self.cfg.input_size

        if explicit in {"nchw", "nhwc"}:
            layout: Literal["nchw", "nhwc"] = explicit  # type: ignore[assignment]
        else:
            if len(shape) == 4:
                dim1, dim3 = shape[1], shape[3]
                if dim3 == 3 and dim1 != 3:
                    layout = "nhwc"
                else:
                    layout = "nchw"
            else:
                layout = "nchw"

        if len(shape) == 4:
            h_dim = shape[1] if layout == "nhwc" else shape[2]
            w_dim = shape[2] if layout == "nhwc" else shape[3]
            if isinstance(h_dim, int) and h_dim >= 8:
                h_size = h_dim
            if isinstance(w_dim, int) and w_dim >= 8:
                w_size = w_dim
        return layout, (h_size, w_size)

    def _resize_pil(self, pil_img: Image.Image) -> Image.Image:
        th, tw = self._input_hw
        if self.cfg.resize_mode == "stretch":
            return pil_img.resize((tw, th), Image.Resampling.BILINEAR)

        # Aspect-ratio preserving shortest-edge resize + center crop
        iw, ih = pil_img.size
        scale = max(tw / float(iw), th / float(ih))
        nw = max(tw, int(round(iw * scale)))
        nh = max(th, int(round(ih * scale)))
        resized = pil_img.resize((nw, nh), Image.Resampling.BILINEAR)
        left = (nw - tw) // 2
        top = (nh - th) // 2
        return resized.crop((left, top, left + tw, top + th))

    def _preprocess(self, img: LoadedImage) -> np.ndarray:
        pil_img = self._resize_pil(Image.fromarray(img.rgb, mode="RGB"))
        arr = np.asarray(pil_img, dtype=np.float32)
        if self.cfg.color_order == "bgr":
            arr = arr[:, :, ::-1]
        if self.cfg.scale_0_1:
            arr = arr / 255.0
        mean = np.array(self.cfg.mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(self.cfg.std, dtype=np.float32).reshape(1, 1, 3)
        norm = (arr - mean) / std
        if self._layout == "nhwc":
            tensor = norm[np.newaxis, ...]
        else:
            tensor = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]
        return np.ascontiguousarray(tensor, dtype=self._input_dtype)

    def embed_image(self, img: LoadedImage) -> np.ndarray:
        """Public thread-safe image embedding helper raising clean errors if session unavailable."""
        if self._load_error is not None or self._session is None or self._input_name is None:
            msg = self._load_error or "ONNX embedding session is not initialized"
            if "not found" in msg.lower():
                raise FileNotFoundError(msg)
            raise RuntimeError(msg)
        return self._embed(img)

    def _embed(self, img: LoadedImage) -> np.ndarray:
        if self._session is None or self._input_name is None:
            raise RuntimeError(self._load_error or "ONNX embedding session is not initialized")
        inp = self._preprocess(img)
        outputs = self._session.run(None, {self._input_name: inp})
        if self.cfg.output_index >= len(outputs):
            raise ValueError(
                f"Configured output_index={self.cfg.output_index} out of range (model returned {len(outputs)} outputs)"
            )
        raw_out = np.asarray(outputs[self.cfg.output_index], dtype=np.float32)
        # Handle ViT/DINOv2/SigLIP 3D patch token outputs (1, tokens, dim)
        if raw_out.ndim == 3:
            if self.cfg.pooling == "mean":
                vec = np.mean(raw_out[0], axis=0).reshape(-1)
            else:
                vec = raw_out[0, 0, :].reshape(-1)
        else:
            vec = raw_out.reshape(-1)
        if not np.all(np.isfinite(vec)):
            raise ValueError("ONNX model produced NaN/Inf embedding values")
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            raise ValueError("ONNX model produced zero-norm embedding vector")
        return vec / norm

    def _embed_reference_cached(self, reference: LoadedImage) -> np.ndarray:
        key: tuple[Any, ...]
        if reference.fmt == "TENSOR":
            digest = hashlib.blake2b(reference.rgb.tobytes(), digest_size=16).hexdigest()
            key = ("mem", reference.width, reference.height, digest)
        else:
            try:
                st = reference.path.stat()
                key = ("file", str(reference.path.resolve()), int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                digest = hashlib.blake2b(reference.rgb.tobytes(), digest_size=16).hexdigest()
                key = ("mem", reference.width, reference.height, digest)
        with self._ref_lock:
            cached = self._ref_cache.get(key)
            if cached is not None:
                self._ref_cache.move_to_end(key)
                return cached
        emb = self._embed(reference)
        with self._ref_lock:
            self._ref_cache[key] = emb
            if len(self._ref_cache) > _MAX_REF_CACHE_ENTRIES:
                self._ref_cache.popitem(last=False)
        return emb

    def evaluate(
        self, candidate: LoadedImage, reference: LoadedImage | None
    ) -> GateResult:
        if not self.cfg.enabled:
            return GateResult(
                gate="onnx_embedding", status="SKIPPED", message="Disabled by policy"
            )

        if self._load_error is not None or self._session is None:
            status: Literal["PASS", "REVIEW", "REJECT", "SKIPPED"] = "REJECT" if self.cfg.required else "REVIEW"
            msg = self._load_error or "ONNX session unavailable"
            if not self.cfg.required:
                sys.stderr.write(
                    f"[imageseal] WARNING: onnx_embedding unavailable ({msg}); routing to REVIEW (fail-closed).\n"
                )
            return GateResult(
                gate="onnx_embedding",
                status=status,
                reason_code="MODEL_UNAVAILABLE",
                hard_gate=self.cfg.required,
                metrics={"required": self.cfg.required},
                message=msg,
            )

        if reference is None:
            status = "REJECT" if self.cfg.required else "REVIEW"
            if not self.cfg.required:
                sys.stderr.write(
                    "[imageseal] WARNING: onnx_embedding enabled without reference image; "
                    "routing to REVIEW (fail-closed).\n"
                )
            return GateResult(
                gate="onnx_embedding",
                status=status,
                reason_code="REFERENCE_MISSING",
                hard_gate=self.cfg.required,
                metrics={"required": self.cfg.required},
                message="Reference image required for ONNX embedding similarity check",
            )

        try:
            emb_c = self._embed(candidate)
            emb_r = self._embed_reference_cached(reference)
            cosine = float(np.dot(emb_c, emb_r))
            if not math.isfinite(cosine):
                raise ValueError("Cosine similarity is NaN/Inf")
        except Exception as exc:
            status = "REJECT" if self.cfg.required else "REVIEW"
            if not self.cfg.required:
                sys.stderr.write(
                    f"[imageseal] WARNING: onnx_embedding inference failed ({exc}); routing to REVIEW (fail-closed).\n"
                )
            return GateResult(
                gate="onnx_embedding",
                status=status,
                reason_code="INFERENCE_ERROR",
                hard_gate=self.cfg.required,
                metrics={"required": self.cfg.required},
                message=f"ONNX inference failed: {exc}",
            )

        metrics = {
            "cosine_similarity": round(cosine, 4),
            "min_cosine": self.cfg.min_cosine,
            "embedding_dim": int(emb_c.size),
            "detected_layout": self._layout,
            "input_hw": f"{self._input_hw[0]}x{self._input_hw[1]}",
            "color_order": self.cfg.color_order,
            "pooling": self.cfg.pooling,
            "active_provider": self._active_provider,
        }

        if cosine < self.cfg.min_cosine:
            return GateResult(
                gate="onnx_embedding",
                status="REJECT",
                reason_code="EMBEDDING_DRIFT",
                metrics=metrics,
                message=f"Embedding cosine {cosine:.4f} below threshold {self.cfg.min_cosine:.4f}",
            )

        return GateResult(
            gate="onnx_embedding", status="PASS", metrics=metrics, message="OK"
        )
