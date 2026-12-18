"""L2 optional CPU-ONNX multi-person face identity gate.

Detects two real-world multi-character AIGC failures in one pass:
1. Check A — Intra-Frame Face Cloning (``DUPLICATE_IDENTITY_IN_FRAME``):
   Two distinct faces in the same image share the same identity.
2. Check B — Multi-Character Cast Identity Drift (``CHARACTER_IDENTITY_MISMATCH``):
   One or more required cast members (supplied via ``cast_references`` / ``--cast``)
   fail exact 1-to-1 face-embedding verification against their reference portraits.

Supported ONNX detector architectures (``detector_arch``):
- ``"scrfd"``: InsightFace SCRFD (6-output boxes+scores or 9-output boxes+scores+5pt landmarks
  across strides [8, 16, 32], e.g. ``det_10g.onnx``, ``det_2.5g.onnx``, ``det_500m.onnx``).
- ``"ultraface"``: UltraFace 2-output (``scores [1,N,2]``, ``boxes [1,N,4]``, e.g. ``version-RFB-320.onnx``).
- ``"xyxy_score"``: Pre-decoded single-tensor ``[N, >=5]`` or ``[1, N, >=5]`` (``[x1, y1, x2, y2, score]``).
- ``"auto"``: Deterministic dispatch by output count/shapes; unrecognized schemas fail closed to ``INFERENCE_ERROR``.

Recognizer preprocessing applies pure-NumPy 5-point Umeyama similarity alignment to the standard
112x112 ArcFace/SFace template when 5 landmarks are available, or an aspect-preserving square crop
fallback when landmarks are absent. Zero mandatory extra dependencies (reuses optional ``imageseal[onnx]``).
"""

from __future__ import annotations

import hashlib
import math
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from PIL import Image

from imageseal.gates_l1 import GateResult
from imageseal.gates_l2 import ORT_AVAILABLE, _get_or_create_session, resolve_ort_providers
from imageseal.io import LoadedImage
from imageseal.io import check_no_symlink_in_path as _check_no_symlink_in_path
from imageseal.policy import FaceIdentityGateConfig

FaceDetectorFn = Callable[[LoadedImage], Sequence["FaceBox"]]
FaceEmbedderFn = Callable[[np.ndarray], np.ndarray]

# Canonical InsightFace / ArcFace 5-point template for 112x112 aligned faces
_ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class FaceBox:
    """Axis-aligned face bounding box in pixel coordinates with optional 5-point landmarks."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0
    landmarks: tuple[tuple[float, float], ...] | None = None

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


def _iou(a: FaceBox, b: FaceBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


def nms_face_boxes(boxes: Sequence[FaceBox], iou_threshold: float) -> list[FaceBox]:
    """Class-agnostic greedy NMS so overlapping boxes on one face never trigger false clones."""
    ordered = sorted(boxes, key=lambda b: (b.score, b.area), reverse=True)
    kept: list[FaceBox] = []
    for cand in ordered:
        if all(_iou(cand, prev) < iou_threshold for prev in kept):
            kept.append(cand)
    return kept


def _clip_box_to_image(box: FaceBox, width: int, height: int) -> FaceBox | None:
    x1 = max(0.0, min(float(width), box.x1))
    y1 = max(0.0, min(float(height), box.y1))
    x2 = max(0.0, min(float(width), box.x2))
    y2 = max(0.0, min(float(height), box.y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, score=box.score, landmarks=box.landmarks)


def _estimate_similarity_transform_2d(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Umeyama 2D similarity transform mapping src (5,2) -> dst (5,2); returns 2x3 matrix."""
    if src.shape != (5, 2) or dst.shape != (5, 2):
        return None
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        return None
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    src_var = float(np.mean(np.sum(src_demean**2, axis=1)))
    if src_var <= 1e-8:
        return None
    cov = (dst_demean.T @ src_demean) / float(src.shape[0])
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1] = -1.0
    rot = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d)) / src_var
    if not math.isfinite(scale) or scale <= 1e-6:
        return None
    trans = dst_mean - scale * (rot @ src_mean)
    mat = np.zeros((2, 3), dtype=np.float64)
    mat[:, :2] = scale * rot
    mat[:, 2] = trans
    return mat


def _align_face_5pt(rgb: np.ndarray, landmarks: Sequence[tuple[float, float]], out_hw: tuple[int, int]) -> np.ndarray | None:
    """Warp RGB face to canonical 5-point ArcFace/SFace template using Pillow AFFINE transform."""
    ih, iw = out_hw
    src = np.asarray(landmarks, dtype=np.float64)
    dst = _ARCFACE_DST_112.copy()
    dst[:, 0] *= float(iw) / 112.0
    dst[:, 1] *= float(ih) / 112.0
    fwd = _estimate_similarity_transform_2d(src, dst)
    if fwd is None:
        return None
    # Pillow Image.transform(AFFINE) expects the inverse mapping: output (x', y') -> input (x, y)
    fwd_3x3 = np.vstack([fwd, [0.0, 0.0, 1.0]])
    try:
        inv_3x3 = np.linalg.inv(fwd_3x3)
    except np.linalg.LinAlgError:
        return None
    coeffs = (
        float(inv_3x3[0, 0]),
        float(inv_3x3[0, 1]),
        float(inv_3x3[0, 2]),
        float(inv_3x3[1, 0]),
        float(inv_3x3[1, 1]),
        float(inv_3x3[1, 2]),
    )
    warped = Image.fromarray(rgb, mode="RGB").transform(
        (iw, ih),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(warped, dtype=np.uint8)


def _crop_face_rgb(rgb: np.ndarray, box: FaceBox, margin: float = 0.15) -> np.ndarray | None:
    """Aspect-preserving square crop centered on the face box (drops out-of-bounds/degenerate boxes)."""
    h, w = rgb.shape[:2]
    clipped = _clip_box_to_image(box, w, h)
    if clipped is None:
        return None
    cx = 0.5 * (clipped.x1 + clipped.x2)
    cy = 0.5 * (clipped.y1 + clipped.y2)
    side = max(clipped.width, clipped.height) * (1.0 + 2.0 * margin)
    half = 0.5 * side
    x1 = max(0, int(math.floor(cx - half)))
    y1 = max(0, int(math.floor(cy - half)))
    x2 = min(w, int(math.ceil(cx + half)))
    y2 = min(h, int(math.ceil(cy + half)))
    if x2 <= x1 or y2 <= y1:
        return None
    return rgb[y1:y2, x1:x2]


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    if flat.size == 0 or not np.all(np.isfinite(flat)):
        raise ValueError("Face embedding contains NaN/Inf or is empty")
    norm = float(np.linalg.norm(flat))
    if norm <= 1e-12:
        raise ValueError("Face embedding norm is zero")
    return flat / norm


def _best_one_to_one_assignment(sim_matrix: np.ndarray) -> dict[int, tuple[int | None, float]]:
    """Exact O(n^3) Hungarian (Kuhn-Munkres) maximum-weight 1-to-1 assignment for any rectangular matrix."""
    n_cast, n_faces = sim_matrix.shape
    if n_cast == 0:
        return {}
    if n_faces == 0:
        return {r: (None, -1.0) for r in range(n_cast)}

    # Standard Jonker-Volgenant / Kuhn-Munkres minimization on square padded cost matrix
    size = max(n_cast, n_faces)
    max_val = float(np.max(sim_matrix))
    # Pad dummy columns/rows with high cost (= low similarity -2.0) so real matches are preferred
    pad_sim = np.full((size, size), -2.0, dtype=np.float64)
    pad_sim[:n_cast, :n_faces] = sim_matrix.astype(np.float64)
    cost = max_val - pad_sim

    u = np.zeros(size + 1, dtype=np.float64)
    v = np.zeros(size + 1, dtype=np.float64)
    p = np.zeros(size + 1, dtype=np.int64)
    way = np.zeros(size + 1, dtype=np.int64)

    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = np.full(size + 1, math.inf, dtype=np.float64)
        used = np.zeros(size + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = math.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, size + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col: dict[int, int] = {}
    for j in range(1, size + 1):
        if p[j] > 0:
            row_to_col[int(p[j]) - 1] = j - 1

    out: dict[int, tuple[int | None, float]] = {}
    for r in range(n_cast):
        c = row_to_col.get(r)
        if c is not None and c < n_faces:
            out[r] = (c, float(sim_matrix[r, c]))
        else:
            out[r] = (None, -1.0)
    return out


class FaceIdentityGate:
    """Optional CPU-ONNX dual-check face identity gate (Check A clones + Check B cast matching)."""

    def __init__(
        self,
        cfg: FaceIdentityGateConfig,
        *,
        detector: FaceDetectorFn | None = None,
        embedder: FaceEmbedderFn | None = None,
    ) -> None:
        self.cfg = cfg
        self._detector_fn = detector
        self._embedder_fn = embedder
        self._det_session: Any = None
        self._rec_session: Any = None
        self._det_input_name: str = ""
        self._rec_input_name: str = ""
        self._det_layout: Literal["NCHW", "NHWC"] = "NCHW"
        self._rec_layout: Literal["NCHW", "NHWC"] = "NCHW"
        self._det_input_hw: tuple[int, int] = (cfg.detector_input_size, cfg.detector_input_size)
        self._rec_input_hw: tuple[int, int] = (cfg.recognizer_input_size, cfg.recognizer_input_size)
        self._det_dtype: Any = np.float32
        self._rec_dtype: Any = np.float32
        self._load_error: str | None = None
        self._ref_cache: OrderedDict[tuple[Any, ...], tuple[np.ndarray, bool]] = OrderedDict()
        self._ref_lock = threading.Lock()
        self._warned_lock = threading.Lock()
        self._warned_keys: set[str] = set()

        if cfg.enabled:
            self._init_sessions()

    def _warn_once(self, key: str, message: str) -> None:
        with self._warned_lock:
            if key in self._warned_keys:
                return
            self._warned_keys.add(key)
        sys.stderr.write(message)

    def _init_sessions(self) -> None:
        need_det = self._detector_fn is None
        need_rec = self._embedder_fn is None
        # Always enforce path security on configured model paths BEFORE checking optional runtime availability
        if need_det and self.cfg.detector_model_path:
            _check_no_symlink_in_path(Path(self.cfg.detector_model_path))
        if need_rec and self.cfg.recognizer_model_path:
            _check_no_symlink_in_path(Path(self.cfg.recognizer_model_path))
        if not need_det and not need_rec:
            return
        if not ORT_AVAILABLE:
            self._load_error = (
                "onnxruntime is not installed. Install optional dependency via `pip install 'imageseal[onnx]'`."
            )
            return

        providers = resolve_ort_providers(self.cfg.device)
        if not providers:
            self._load_error = f"No supported ONNX Runtime execution provider available for device='{self.cfg.device}'."
            return

        if need_det:
            det_path_str = self.cfg.detector_model_path
            if not det_path_str:
                self._load_error = "Face detector ONNX model not found: ''"
                return
            det_p = Path(det_path_str)
            _check_no_symlink_in_path(det_p)
            if not det_p.is_file():
                self._load_error = f"Face detector ONNX model not found: '{det_path_str}'"
                return
            try:
                self._det_session, _ = _get_or_create_session(str(det_p), tuple(providers))
                inp = self._det_session.get_inputs()[0]
                self._det_input_name = inp.name
                self._det_dtype = np.float16 if getattr(inp, "type", "") == "tensor(float16)" else np.float32
                self._det_layout, self._det_input_hw = self._infer_layout_hw(
                    inp.shape, self.cfg.detector_input_size
                )
            except Exception as exc:
                self._load_error = f"Failed to load face detector ONNX model: {exc}"
                return

        if need_rec:
            rec_path_str = self.cfg.recognizer_model_path
            if not rec_path_str:
                self._load_error = "Face recognizer ONNX model not found: ''"
                return
            rec_p = Path(rec_path_str)
            _check_no_symlink_in_path(rec_p)
            if not rec_p.is_file():
                self._load_error = f"Face recognizer ONNX model not found: '{rec_path_str}'"
                return
            try:
                self._rec_session, _ = _get_or_create_session(str(rec_p), tuple(providers))
                inp = self._rec_session.get_inputs()[0]
                self._rec_input_name = inp.name
                self._rec_dtype = np.float16 if getattr(inp, "type", "") == "tensor(float16)" else np.float32
                self._rec_layout, self._rec_input_hw = self._infer_layout_hw(
                    inp.shape, self.cfg.recognizer_input_size
                )
            except Exception as exc:
                self._load_error = f"Failed to load face recognizer ONNX model: {exc}"
                return

    @staticmethod
    def _infer_layout_hw(shape: Sequence[Any], fallback_size: int) -> tuple[Literal["NCHW", "NHWC"], tuple[int, int]]:
        layout: Literal["NCHW", "NHWC"] = "NCHW"
        ih = iw = fallback_size
        if len(shape) == 4:
            if shape[3] == 3 and shape[1] != 3:
                layout = "NHWC"
                if isinstance(shape[1], int) and shape[1] > 0:
                    ih = shape[1]
                if isinstance(shape[2], int) and shape[2] > 0:
                    iw = shape[2]
            else:
                layout = "NCHW"
                if isinstance(shape[2], int) and shape[2] > 0:
                    ih = shape[2]
                if isinstance(shape[3], int) and shape[3] > 0:
                    iw = shape[3]
        return layout, (ih, iw)

    def _preprocess_tensor(
        self,
        rgb: np.ndarray,
        hw: tuple[int, int],
        layout: Literal["NCHW", "NHWC"],
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        color_order: str,
        dtype: Any,
        *,
        letterbox: bool = False,
    ) -> tuple[np.ndarray, float]:
        ih, iw = hw
        h, w = rgb.shape[:2]
        scale = 1.0
        if letterbox:
            scale = min(float(iw) / float(max(1, w)), float(ih) / float(max(1, h)))
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            resized = Image.fromarray(rgb, mode="RGB").resize((nw, nh), Image.Resampling.BILINEAR)
            canvas = np.zeros((ih, iw, 3), dtype=np.uint8)
            canvas[:nh, :nw] = np.asarray(resized, dtype=np.uint8)
            arr = canvas.astype(np.float32) / 255.0
        else:
            if (h, w) != (ih, iw):
                pil = Image.fromarray(rgb, mode="RGB").resize((iw, ih), Image.Resampling.BILINEAR)
                arr = np.asarray(pil, dtype=np.float32) / 255.0
            else:
                arr = rgb.astype(np.float32) / 255.0

        if color_order.upper() == "BGR":
            arr = arr[..., ::-1]
        m = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        s = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        arr = (arr - m) / s
        if layout == "NCHW":
            arr = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(arr, axis=0).astype(dtype), scale

    def _decode_scrfd(
        self,
        outs: Sequence[np.ndarray],
        det_hw: tuple[int, int],
        scale: float,
    ) -> list[FaceBox]:
        """Decode InsightFace SCRFD 6-output (scores+bboxes) or 9-output (+5pt kps) across strides [8,16,32]."""
        n_out = len(outs)
        if n_out not in {6, 9}:
            raise ValueError(f"SCRFD expects 6 or 9 output tensors, got {n_out}")
        has_kps = n_out == 9
        fmc = 3
        strides = (8, 16, 32)
        ih, iw = det_hw

        # Normalize shapes to 2D
        arrs = [np.asarray(o, dtype=np.float32) for o in outs]
        arrs = [a[0] if (a.ndim == 3 and a.shape[0] == 1) else a for a in arrs]

        boxes: list[FaceBox] = []
        for idx, stride in enumerate(strides):
            scores = arrs[idx].reshape(-1)
            bbox_preds = arrs[idx + fmc].reshape(-1, 4) * float(stride)
            kps_preds = arrs[idx + 2 * fmc].reshape(-1, 10) * float(stride) if has_kps else None

            fh = ih // stride
            fw = iw // stride
            n_cells = fh * fw
            if n_cells <= 0 or scores.size == 0 or scores.size % n_cells != 0:
                raise ValueError(
                    f"SCRFD stride-{stride} score size {scores.size} does not divide grid {fh}x{fw}"
                )
            num_anchors = scores.size // n_cells
            if bbox_preds.shape[0] != scores.size:
                raise ValueError(
                    f"SCRFD stride-{stride} bbox count {bbox_preds.shape[0]} != score count {scores.size}"
                )

            yy, xx = np.mgrid[0:fh, 0:fw]
            centers = np.stack([xx, yy], axis=-1).reshape(-1, 2).astype(np.float32) * float(stride)
            if num_anchors > 1:
                centers = np.repeat(centers, num_anchors, axis=0)

            keep = np.where(scores >= self.cfg.min_det_score)[0]
            for k in keep:
                sc = float(scores[k])
                if not math.isfinite(sc):
                    continue
                cx, cy = float(centers[k, 0]), float(centers[k, 1])
                x1 = (cx - float(bbox_preds[k, 0])) / scale
                y1 = (cy - float(bbox_preds[k, 1])) / scale
                x2 = (cx + float(bbox_preds[k, 2])) / scale
                y2 = (cy + float(bbox_preds[k, 3])) / scale
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                    continue
                lm: tuple[tuple[float, float], ...] | None = None
                if kps_preds is not None:
                    pts = []
                    for p_i in range(5):
                        px = (cx + float(kps_preds[k, 2 * p_i])) / scale
                        py = (cy + float(kps_preds[k, 2 * p_i + 1])) / scale
                        pts.append((px, py))
                    if all(math.isfinite(px) and math.isfinite(py) for px, py in pts):
                        lm = tuple(pts)
                boxes.append(FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, score=sc, landmarks=lm))
        return boxes

    def _decode_ultraface(
        self,
        outs: Sequence[np.ndarray],
        img_w: int,
        img_h: int,
    ) -> list[FaceBox]:
        """Decode UltraFace 2-output (scores [1,N,2], boxes [1,N,4]) normalized coordinates."""
        if len(outs) != 2:
            raise ValueError(f"UltraFace expects 2 output tensors (scores, boxes), got {len(outs)}")
        a0 = np.asarray(outs[0], dtype=np.float32)
        a1 = np.asarray(outs[1], dtype=np.float32)
        if a0.ndim == 3 and a0.shape[0] == 1:
            a0 = a0[0]
        if a1.ndim == 3 and a1.shape[0] == 1:
            a1 = a1[0]
        if a0.ndim != 2 or a1.ndim != 2 or a0.shape[0] != a1.shape[0]:
            raise ValueError(f"Unexpected UltraFace output shapes: {a0.shape}, {a1.shape}")
        if a0.shape[1] == 2 and a1.shape[1] == 4:
            scores, raw_boxes = a0[:, 1], a1
        elif a1.shape[1] == 2 and a0.shape[1] == 4:
            scores, raw_boxes = a1[:, 1], a0
        else:
            raise ValueError(f"Unexpected UltraFace channel dims: {a0.shape}, {a1.shape}")

        keep = np.where(scores >= self.cfg.min_det_score)[0]
        boxes: list[FaceBox] = []
        for k in keep:
            sc = float(scores[k])
            x1, y1, x2, y2 = (
                float(raw_boxes[k, 0]) * img_w,
                float(raw_boxes[k, 1]) * img_h,
                float(raw_boxes[k, 2]) * img_w,
                float(raw_boxes[k, 3]) * img_h,
            )
            if all(math.isfinite(v) for v in (x1, y1, x2, y2, sc)):
                boxes.append(FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, score=sc))
        return boxes

    def _decode_xyxy_score(
        self,
        outs: Sequence[np.ndarray],
        det_hw: tuple[int, int],
        img_w: int,
        img_h: int,
    ) -> list[FaceBox]:
        if len(outs) < 1:
            raise ValueError("Detector ONNX model produced 0 outputs")
        arr = np.asarray(outs[0], dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] < 5:
            raise ValueError(
                f"Unsupported detector output shape {arr.shape} for detector_arch='xyxy_score'; "
                "expected (N, >=5) [x1, y1, x2, y2, score] or use detector_arch='scrfd'/'ultraface'."
            )
        ih, iw = det_hw
        sx = img_w / float(iw)
        sy = img_h / float(ih)
        boxes: list[FaceBox] = []
        for row in arr:
            x1, y1, x2, y2, score = (float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]))
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2, score)):
                continue
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
                x1, x2 = x1 * img_w, x2 * img_w
                y1, y2 = y1 * img_h, y2 * img_h
            else:
                x1, x2 = x1 * sx, x2 * sx
                y1, y2 = y1 * sy, y2 * sy
            boxes.append(FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, score=score))
        return boxes

    def _detect_faces_raw(self, img: LoadedImage) -> list[FaceBox]:
        if self._detector_fn is not None:
            return list(self._detector_fn(img))
        assert self._det_session is not None
        arch = self.cfg.detector_arch.lower()
        n_outputs = len(self._det_session.get_outputs())
        if arch == "auto":
            if n_outputs in {6, 9}:
                arch = "scrfd"
            elif n_outputs == 2:
                arch = "ultraface"
            elif n_outputs == 1:
                arch = "xyxy_score"
            else:
                raise ValueError(
                    f"Unsupported face detector ONNX output count ({n_outputs}) for detector_arch='auto'. "
                    "Supported architectures: scrfd (6/9 outputs), ultraface (2 outputs), xyxy_score (1 output)."
                )

        if arch == "scrfd":
            det_mean = self.cfg.detector_mean or (0.5, 0.5, 0.5)
            det_std = self.cfg.detector_std or (0.5019608, 0.5019608, 0.5019608)  # 128/255
            tensor, scale = self._preprocess_tensor(
                img.rgb,
                self._det_input_hw,
                self._det_layout,
                mean=det_mean,
                std=det_std,
                color_order=self.cfg.detector_color_order,
                dtype=self._det_dtype,
                letterbox=True,
            )
            outs = self._det_session.run(None, {self._det_input_name: tensor})
            return self._decode_scrfd(outs, self._det_input_hw, scale)

        if arch == "ultraface":
            det_mean = self.cfg.detector_mean or (0.4980392, 0.4980392, 0.4980392)  # 127/255
            det_std = self.cfg.detector_std or (0.5019608, 0.5019608, 0.5019608)
            tensor, _ = self._preprocess_tensor(
                img.rgb,
                self._det_input_hw,
                self._det_layout,
                mean=det_mean,
                std=det_std,
                color_order=self.cfg.detector_color_order,
                dtype=self._det_dtype,
                letterbox=False,
            )
            outs = self._det_session.run(None, {self._det_input_name: tensor})
            return self._decode_ultraface(outs, img.width, img.height)

        if arch == "xyxy_score":
            det_mean = self.cfg.detector_mean or (0.0, 0.0, 0.0)
            det_std = self.cfg.detector_std or (1.0, 1.0, 1.0)
            tensor, _ = self._preprocess_tensor(
                img.rgb,
                self._det_input_hw,
                self._det_layout,
                mean=det_mean,
                std=det_std,
                color_order=self.cfg.detector_color_order,
                dtype=self._det_dtype,
                letterbox=False,
            )
            outs = self._det_session.run(None, {self._det_input_name: tensor})
            return self._decode_xyxy_score(outs, self._det_input_hw, img.width, img.height)

        raise ValueError(f"Unsupported detector_arch: '{arch}'")

    def _detect_filtered_faces(self, img: LoadedImage) -> list[FaceBox]:
        raw = self._detect_faces_raw(img)
        filtered: list[FaceBox] = []
        for b in raw:
            clipped = _clip_box_to_image(b, img.width, img.height)
            if clipped is None:
                continue
            if clipped.score >= self.cfg.min_det_score and min(clipped.width, clipped.height) >= self.cfg.min_face_px:
                filtered.append(clipped)
        merged = nms_face_boxes(filtered, self.cfg.nms_iou_threshold)
        return merged[: self.cfg.max_faces]

    def _extract_face_patch(self, rgb: np.ndarray, box: FaceBox) -> np.ndarray | None:
        if box.landmarks is not None and len(box.landmarks) == 5:
            aligned = _align_face_5pt(rgb, box.landmarks, self._rec_input_hw)
            if aligned is not None:
                return aligned
        return _crop_face_rgb(rgb, box)

    def _embed_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        if self._embedder_fn is not None:
            return _l2_normalize(self._embedder_fn(crop_rgb))
        assert self._rec_session is not None
        tensor, _ = self._preprocess_tensor(
            crop_rgb,
            self._rec_input_hw,
            self._rec_layout,
            mean=self.cfg.mean,
            std=self.cfg.std,
            color_order=self.cfg.color_order,
            dtype=self._rec_dtype,
            letterbox=False,
        )
        outs = self._rec_session.run(None, {self._rec_input_name: tensor})
        vec = np.asarray(outs[0], dtype=np.float32)
        if vec.ndim == 4:
            vec = vec.mean(axis=(1, 2)) if self._rec_layout == "NHWC" else vec.mean(axis=(2, 3))
        elif vec.ndim == 3:
            vec = vec.mean(axis=1)
        return _l2_normalize(vec[0] if vec.ndim >= 2 else vec)

    def _reference_cache_key(self, name: str, ref_img: LoadedImage) -> tuple[Any, ...]:
        if ref_img.fmt != "TENSOR":
            try:
                st = ref_img.path.stat()
                return (name, str(ref_img.path), st.st_mtime_ns, st.st_size, ref_img.width, ref_img.height)
            except OSError:
                pass
        digest = hashlib.blake2b(ref_img.rgb.tobytes(), digest_size=12).hexdigest()
        return (name, ref_img.width, ref_img.height, digest)

    def _embed_reference_cast(self, name: str, ref_img: LoadedImage) -> tuple[np.ndarray, bool]:
        key = self._reference_cache_key(name, ref_img)
        with self._ref_lock:
            cached = self._ref_cache.get(key)
            if cached is not None:
                self._ref_cache.move_to_end(key)
                return cached

        faces = self._detect_filtered_faces(ref_img)
        ref_face_detected = bool(faces)
        if faces:
            primary = max(faces, key=lambda b: (b.area, b.score))
            patch = self._extract_face_patch(ref_img.rgb, primary)
            crop = patch if patch is not None else ref_img.rgb
        else:
            raise ValueError(
                f"Cast reference '{name}' contains 0 detectable faces; provide a clear portrait reference."
            )
        emb = self._embed_crop(crop)

        with self._ref_lock:
            self._ref_cache[key] = (emb, ref_face_detected)
            if len(self._ref_cache) > 64:
                self._ref_cache.popitem(last=False)
        return emb, ref_face_detected

    def _fail_closed(self, reason_code: str, message: str) -> GateResult:
        status: Literal["PASS", "REVIEW", "REJECT", "SKIPPED"] = "REJECT" if self.cfg.required else "REVIEW"
        if not self.cfg.required or reason_code == "INFERENCE_ERROR":
            self._warn_once(
                f"{reason_code}:{message}",
                f"[imageseal] WARNING: face_identity unavailable/failed ({message}); "
                f"routing to {status} (fail-closed).\n",
            )
        return GateResult(
            gate="face_identity",
            status=status,
            reason_code=reason_code,
            hard_gate=self.cfg.required,
            metrics={"required": self.cfg.required},
            message=message,
        )

    def evaluate(
        self,
        candidate: LoadedImage,
        cast_references: Mapping[str, LoadedImage] | None = None,
    ) -> GateResult:
        if not self.cfg.enabled:
            return GateResult(gate="face_identity", status="SKIPPED", message="Disabled by policy")

        if self._load_error is not None:
            return self._fail_closed("MODEL_UNAVAILABLE", self._load_error)

        # Short-circuit when neither Check A nor Check B has work to perform
        if not self.cfg.check_clones and not cast_references:
            return GateResult(
                gate="face_identity",
                status="PASS",
                metrics={"faces_detected": 0, "max_pair_cosine": None, "clone_pair": None},
                message="Face identity OK (check_clones=false and no cast_references)",
            )

        try:
            faces = self._detect_filtered_faces(candidate)
            face_embs: list[np.ndarray] = []
            for b in faces:
                patch = self._extract_face_patch(candidate.rgb, b)
                if patch is None:
                    continue
                face_embs.append(self._embed_crop(patch))
        except Exception as exc:
            return self._fail_closed("INFERENCE_ERROR", f"Face identity inference failed: {exc}")

        n_faces = len(face_embs)
        max_pair_cosine: float | None = None
        clone_pair: list[int] | None = None
        clone_status: Literal["PASS", "REVIEW", "REJECT"] = "PASS"

        # Check A: Intra-frame face cloning (only possible with >= 2 distinct faces)
        if self.cfg.check_clones and n_faces >= 2:
            best_cos = -2.0
            best_pair = (0, 1)
            for i in range(n_faces):
                for j in range(i + 1, n_faces):
                    c = float(np.dot(face_embs[i], face_embs[j]))
                    if not math.isfinite(c):
                        return self._fail_closed("INFERENCE_ERROR", "Pairwise face cosine is NaN/Inf")
                    if c > best_cos:
                        best_cos = c
                        best_pair = (i, j)
            max_pair_cosine = round(best_cos, 4)
            if best_cos >= self.cfg.clone_reject_cosine:
                clone_status = "REJECT"
                clone_pair = [best_pair[0], best_pair[1]]
            elif best_cos >= self.cfg.clone_review_cosine:
                clone_status = "REVIEW"
                clone_pair = [best_pair[0], best_pair[1]]

        # Check B: Multi-character cast 1-to-1 reference identity verification
        cast_matches: dict[str, dict[str, Any]] = {}
        mismatched_cast: list[str] = []
        borderline_cast: list[str] = []
        cast_status: Literal["PASS", "REVIEW", "REJECT"] = "PASS"

        if cast_references:
            cast_names = sorted(cast_references.keys())
            try:
                ref_pairs = [self._embed_reference_cast(name, cast_references[name]) for name in cast_names]
            except Exception as exc:
                return self._fail_closed("INFERENCE_ERROR", f"Cast reference embedding failed: {exc}")

            sim_matrix = np.zeros((len(cast_names), n_faces), dtype=np.float32)
            for r_idx, (r_emb, _) in enumerate(ref_pairs):
                for f_idx, f_emb in enumerate(face_embs):
                    c = float(np.dot(r_emb, f_emb))
                    if not math.isfinite(c):
                        return self._fail_closed("INFERENCE_ERROR", "Cast cosine similarity is NaN/Inf")
                    sim_matrix[r_idx, f_idx] = c

            assignment = _best_one_to_one_assignment(sim_matrix)
            for r_idx, name in enumerate(cast_names):
                match_idx, sim_val = assignment[r_idx]
                _, ref_detected = ref_pairs[r_idx]
                cast_matches[name] = {
                    "face_index": match_idx,
                    "cosine": round(sim_val, 4) if match_idx is not None else None,
                    "ref_face_detected": ref_detected,
                }
                if f_idx is None or sim_val < self.cfg.cast_reject_cosine:
                    mismatched_cast.append(name)
                elif sim_val < self.cfg.cast_review_cosine:
                    borderline_cast.append(name)

            if mismatched_cast:
                cast_status = "REJECT"
            elif borderline_cast:
                cast_status = "REVIEW"

        metrics: dict[str, Any] = {
            "faces_detected": n_faces,
            "max_pair_cosine": max_pair_cosine,
            "clone_pair": clone_pair,
            "clone_reject_cosine": self.cfg.clone_reject_cosine,
            "clone_review_cosine": self.cfg.clone_review_cosine,
        }
        if cast_references:
            metrics["cast_matches"] = cast_matches
            metrics["mismatched_cast"] = mismatched_cast
            metrics["borderline_cast"] = borderline_cast
            metrics["cast_reject_cosine"] = self.cfg.cast_reject_cosine
            metrics["cast_review_cosine"] = self.cfg.cast_review_cosine

        # Surface simultaneous Check A + Check B defects via secondary_reason_codes
        secondary: list[str] = []
        if clone_status == "REJECT":
            if cast_status in {"REJECT", "REVIEW"}:
                secondary.append("CHARACTER_IDENTITY_MISMATCH")
                metrics["secondary_reason_codes"] = secondary
            return GateResult(
                gate="face_identity",
                status="REJECT",
                reason_code="DUPLICATE_IDENTITY_IN_FRAME",
                hard_gate=True,
                metrics=metrics,
                message=(
                    f"Intra-frame face clone detected (faces {clone_pair}, "
                    f"cosine={max_pair_cosine} >= {self.cfg.clone_reject_cosine})"
                    + (f"; cast mismatch for {mismatched_cast or borderline_cast}" if secondary else "")
                ),
            )
        if cast_status == "REJECT":
            if clone_status == "REVIEW":
                secondary.append("DUPLICATE_IDENTITY_IN_FRAME")
                metrics["secondary_reason_codes"] = secondary
            return GateResult(
                gate="face_identity",
                status="REJECT",
                reason_code="CHARACTER_IDENTITY_MISMATCH",
                hard_gate=True,
                metrics=metrics,
                message=(
                    f"Cast identity mismatch/missing for {mismatched_cast} "
                    f"(min required cosine={self.cfg.cast_reject_cosine})"
                ),
            )
        if clone_status == "REVIEW":
            if cast_status == "REVIEW":
                secondary.append("CHARACTER_IDENTITY_MISMATCH")
                metrics["secondary_reason_codes"] = secondary
            return GateResult(
                gate="face_identity",
                status="REVIEW",
                reason_code="DUPLICATE_IDENTITY_IN_FRAME",
                hard_gate=False,
                metrics=metrics,
                message=(
                    f"Borderline intra-frame face similarity (faces {clone_pair}, "
                    f"cosine={max_pair_cosine} >= {self.cfg.clone_review_cosine})"
                ),
            )
        if cast_status == "REVIEW":
            return GateResult(
                gate="face_identity",
                status="REVIEW",
                reason_code="CHARACTER_IDENTITY_MISMATCH",
                hard_gate=False,
                metrics=metrics,
                message=(
                    f"Borderline cast identity match for {borderline_cast} "
                    f"(review threshold={self.cfg.cast_review_cosine})"
                ),
            )

        return GateResult(
            gate="face_identity",
            status="PASS",
            metrics=metrics,
            message=f"Face identity OK ({n_faces} face(s) checked)",
        )
