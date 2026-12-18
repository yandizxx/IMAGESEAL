"""P1 Batch Consistency Gate: O(N) cohort signatures for color, composition, and optional ONNX embeddings.

Key design invariants:
- Single-image pass does NOT guarantee batch consistency.
- Integrated via GatePlugin (never hardcoded into single-image L1 functions).
- O(N) precomputed `BatchImageSignature` avoids O(N^2) histogram/gradient/ONNX recomputation and
  allows `run_batch_qa` to evaluate large disk batches without holding full pixel buffers in RAM.
- Small-batch protection: batches below `min_batch_size` (without external reference) return SKIPPED
  with `BATCH_TOO_SMALL` rather than false-positive outlier rejection.
- Explicit degradation (`MODEL_UNAVAILABLE` / `UNAVAILABLE`) when ONNX runtime or model is absent.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from imageseal.gates_l1 import GateResult, _rgb_to_luma
from imageseal.gates_l2 import ONNXEmbeddingGate
from imageseal.io import LoadedImage
from imageseal.policy import BatchConsistencyGateConfig, ONNXEmbeddingConfig


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.zeros_like(arr)
    return arr / norm


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_l2_normalize(a), _l2_normalize(b)))


def _color_histogram_signature(img: LoadedImage, bins: int = 16) -> np.ndarray:
    """Compute a normalized 3x16-bin RGB color histogram signature."""
    rgb = img.rgb
    hists: list[np.ndarray] = []
    for ch in range(3):
        h, _ = np.histogram(rgb[:, :, ch], bins=bins, range=(0, 256))
        h = h.astype(np.float32)
        total = float(h.sum())
        if total > 0:
            h /= total
        hists.append(h)
    return np.concatenate(hists, axis=0)


def _composition_template_signature(img: LoadedImage, luma: np.ndarray | None = None) -> np.ndarray:
    """Compute a 3x3 spatial gradient/edge-energy distribution signature."""
    lum = luma if luma is not None else _rgb_to_luma(img.rgb)
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    grad = gx + gy
    h, w = grad.shape
    grid = np.zeros(9, dtype=np.float32)
    idx = 0
    for r in range(3):
        r0 = (r * h) // 3
        r1 = ((r + 1) * h) // 3
        for c in range(3):
            c0 = (c * w) // 3
            c1 = ((c + 1) * w) // 3
            patch = grad[r0:r1, c0:c1]
            grid[idx] = float(patch.mean()) if patch.size else 0.0
            idx += 1
    total = float(grid.sum())
    if total > 1e-9:
        grid /= total
    return grid


def _bhattacharyya_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Bhattacharyya-like distance in [0, 1] for normalized histograms."""
    p_n = np.clip(p, 0.0, None)
    q_n = np.clip(q, 0.0, None)
    ps = float(p_n.sum())
    qs = float(q_n.sum())
    if ps > 0:
        p_n = p_n / ps
    if qs > 0:
        q_n = q_n / qs
    bc = float(np.sum(np.sqrt(p_n * q_n)))
    bc = max(0.0, min(1.0, bc))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


@dataclass(frozen=True)
class BatchImageSignature:
    """Lightweight O(1)-memory visual signature used for O(N) cohort consistency evaluation."""

    item_id: str
    color_hist: np.ndarray
    comp_sig: np.ndarray
    embedding: np.ndarray | None = None
    embedding_status: str = "UNAVAILABLE"


@dataclass(frozen=True)
class BatchCohortStats:
    """Precomputed O(N log N) cohort statistics enabling O(1)-per-image outlier evaluation."""

    valid_count: int
    centroid_color: np.ndarray | None
    color_med: float
    color_mad: float
    centroid_comp: np.ndarray | None
    emb_sum: np.ndarray | None
    emb_count: int


class BatchConsistencyGate:
    """Evaluates per-image consistency against batch cohort signatures and optional references."""

    def __init__(
        self,
        cfg: BatchConsistencyGateConfig,
        embedding_encoder: Callable[[LoadedImage], np.ndarray] | None = None,
    ) -> None:
        self.cfg = cfg
        self._embedding_encoder = embedding_encoder
        self._onnx_gate: ONNXEmbeddingGate | None = None
        self._init_lock = threading.Lock()

    def _encode_embedding(self, img: LoadedImage) -> tuple[np.ndarray | None, str]:
        if self._embedding_encoder is not None:
            try:
                vec = self._embedding_encoder(img)
                if not np.all(np.isfinite(vec)):
                    return None, "MODEL_UNAVAILABLE"
                return _l2_normalize(vec), "OK"
            except (FileNotFoundError, RuntimeError, ValueError):
                return None, "MODEL_UNAVAILABLE"
        if not self.cfg.model_path:
            return None, "UNAVAILABLE"
        with self._init_lock:
            if self._onnx_gate is None:
                emb_cfg = ONNXEmbeddingConfig(
                    enabled=True,
                    required=self.cfg.required,
                    model_path=self.cfg.model_path,
                    input_size=self.cfg.input_size,
                    device=self.cfg.device,
                )
                self._onnx_gate = ONNXEmbeddingGate(emb_cfg)
        try:
            vec = self._onnx_gate.embed_image(img)
            if not np.all(np.isfinite(vec)):
                return None, "MODEL_UNAVAILABLE"
            return _l2_normalize(vec), "OK"
        except (FileNotFoundError, RuntimeError, ValueError):
            return None, "MODEL_UNAVAILABLE"

    def extract_signature(
        self,
        img: LoadedImage,
        *,
        item_id: str | None = None,
        luma: np.ndarray | None = None,
    ) -> BatchImageSignature:
        emb, emb_status = self._encode_embedding(img)
        return BatchImageSignature(
            item_id=item_id or str(img.path),
            color_hist=_color_histogram_signature(img),
            comp_sig=_composition_template_signature(img, luma=luma),
            embedding=emb,
            embedding_status=emb_status,
        )

    def _finalize_cohort_result(
        self,
        *,
        total_batch: int,
        color_dist: float,
        color_z: float,
        comp_dev: float,
        cand_sig: BatchImageSignature,
        emb_status: str,
        batch_emb_cosine: float | None,
        ref_emb_cosine: float | None,
        style_emb_cosine: float | None,
    ) -> GateResult:
        outlier_reasons: list[tuple[str, str]] = []
        review_reasons: list[tuple[str, str]] = []

        dist_exceeded = color_dist > self.cfg.max_color_histogram_dist
        z_exceeded = color_z > self.cfg.outlier_z_threshold and color_dist >= self.cfg.min_color_outlier_dist
        if dist_exceeded or z_exceeded:
            if dist_exceeded:
                c_msg = f"Color distribution outlier (dist={color_dist:.3f} > {self.cfg.max_color_histogram_dist:.3f}, z={color_z:.2f})."
            else:
                c_msg = (
                    f"Color distribution z-score outlier (z={color_z:.2f} > {self.cfg.outlier_z_threshold:.2f}, "
                    f"dist={color_dist:.3f} >= floor {self.cfg.min_color_outlier_dist:.3f})."
                )
            outlier_reasons.append(("BATCH_COLOR_OUTLIER", c_msg))
        if comp_dev > self.cfg.max_composition_deviation:
            review_reasons.append(
                (
                    "BATCH_COMPOSITION_DEVIATION",
                    f"Composition template deviation {comp_dev:.3f} > {self.cfg.max_composition_deviation:.3f}.",
                )
            )
        if cand_sig.embedding is None and self.cfg.model_path.strip() and emb_status == "MODEL_UNAVAILABLE":
            review_reasons.append(
                (
                    "MODEL_UNAVAILABLE",
                    "Configured batch consistency ONNX model is unavailable; embedding check skipped (routing to REVIEW).",
                )
            )
        if batch_emb_cosine is not None and batch_emb_cosine < self.cfg.min_style_cosine:
            outlier_reasons.append(
                (
                    "BATCH_STYLE_OUTLIER",
                    f"Batch style/centroid embedding cosine {batch_emb_cosine:.3f} < {self.cfg.min_style_cosine:.3f}.",
                )
            )
        if ref_emb_cosine is not None and ref_emb_cosine < self.cfg.min_identity_cosine:
            outlier_reasons.append(
                (
                    "BATCH_IDENTITY_DRIFT",
                    f"Reference entity/identity cosine {ref_emb_cosine:.3f} < {self.cfg.min_identity_cosine:.3f}.",
                )
            )
        if style_emb_cosine is not None and style_emb_cosine < self.cfg.min_style_cosine:
            outlier_reasons.append(
                (
                    "BATCH_STYLE_OUTLIER",
                    f"Style reference cosine {style_emb_cosine:.3f} < {self.cfg.min_style_cosine:.3f}.",
                )
            )

        metrics: dict[str, Any] = {
            "batch_size": total_batch,
            "color_histogram_dist": round(color_dist, 4),
            "color_z_score": round(color_z, 3),
            "composition_deviation": round(comp_dev, 4),
            "embedding_status": emb_status,
            "batch_embedding_cosine": round(batch_emb_cosine, 4) if batch_emb_cosine is not None else None,
            "reference_embedding_cosine": round(ref_emb_cosine, 4) if ref_emb_cosine is not None else None,
            "style_embedding_cosine": round(style_emb_cosine, 4) if style_emb_cosine is not None else None,
            "outlier_explanations": [msg for _, msg in (outlier_reasons + review_reasons)],
        }
        if outlier_reasons:
            code, msg = outlier_reasons[0]
            return GateResult(
                gate="batch_consistency",
                status="REJECT",
                reason_code=code,
                hard_gate=False,
                metrics=metrics,
                remediation="Align color palette, style LoRA/IP-Adapter weight, or seed with batch anchor.",
                message=msg,
            )
        if review_reasons:
            code, msg = review_reasons[0]
            return GateResult(
                gate="batch_consistency",
                status="REVIEW",
                reason_code=code,
                hard_gate=False,
                metrics=metrics,
                remediation="Inspect batch outlier composition/framing against cohort.",
                message=msg,
            )
        return GateResult(
            gate="batch_consistency",
            status="PASS",
            hard_gate=False,
            metrics=metrics,
            message="Batch consistency passed across active cohort checks.",
        )

    def evaluate_from_signature(
        self,
        cand_sig: BatchImageSignature,
        *,
        peer_signatures: Sequence[BatchImageSignature] = (),
        reference_sig: BatchImageSignature | None = None,
        style_reference_sig: BatchImageSignature | None = None,
    ) -> GateResult:
        if not self.cfg.enabled:
            return GateResult(gate="batch_consistency", status="SKIPPED", hard_gate=False)
        cohort = self.precompute_cohort(peer_signatures, style_reference_sig=style_reference_sig)
        return self.evaluate_with_cohort_stats(
            cand_sig,
            cohort,
            cand_in_valid=False,
            reference_sig=reference_sig,
            style_reference_sig=style_reference_sig,
        )

    def evaluate(
        self,
        candidate: LoadedImage,
        *,
        batch_peers: Sequence[LoadedImage] = (),
        peer_signatures: Sequence[BatchImageSignature] | None = None,
        candidate_signature: BatchImageSignature | None = None,
        reference: LoadedImage | None = None,
        style_reference: LoadedImage | None = None,
    ) -> GateResult:
        if not self.cfg.enabled:
            return GateResult(gate="batch_consistency", status="SKIPPED", hard_gate=False)

        cand_sig = candidate_signature or self.extract_signature(candidate)
        if peer_signatures is not None:
            p_sigs = list(peer_signatures)
        else:
            peers = [p for p in batch_peers if p is not candidate]
            p_sigs = [self.extract_signature(p) for p in peers]

        ref_sig = self.extract_signature(reference) if reference is not None else None
        style_sig = self.extract_signature(style_reference) if style_reference is not None else None
        return self.evaluate_from_signature(
            cand_sig,
            peer_signatures=p_sigs,
            reference_sig=ref_sig,
            style_reference_sig=style_sig,
        )

    @staticmethod
    def precompute_cohort(
        valid_signatures: Sequence[BatchImageSignature],
        *,
        style_reference_sig: BatchImageSignature | None = None,
    ) -> BatchCohortStats:
        """Compute cohort color median/MAD, composition median, and embedding sum once in O(N log N)."""
        color_pool = [p.color_hist for p in valid_signatures]
        if style_reference_sig is not None:
            color_pool.append(style_reference_sig.color_hist)

        centroid_color: np.ndarray | None = None
        color_med = 0.0
        color_mad = 0.0
        if color_pool:
            stacked_c = np.stack(color_pool, axis=0)
            centroid_color = np.median(stacked_c, axis=0)
            peer_dists = np.asarray([_bhattacharyya_distance(pc, centroid_color) for pc in color_pool], dtype=np.float32)
            color_med = float(np.median(peer_dists))
            color_mad = float(np.median(np.abs(peer_dists - color_med))) * 1.4826

        centroid_comp: np.ndarray | None = None
        if valid_signatures:
            centroid_comp = np.median(np.stack([p.comp_sig for p in valid_signatures], axis=0), axis=0)

        valid_embs = [p.embedding for p in valid_signatures if p.embedding is not None]
        emb_sum = np.sum(np.stack(valid_embs, axis=0), axis=0) if valid_embs else None
        return BatchCohortStats(
            valid_count=len(valid_signatures),
            centroid_color=centroid_color,
            color_med=color_med,
            color_mad=color_mad,
            centroid_comp=centroid_comp,
            emb_sum=emb_sum,
            emb_count=len(valid_embs),
        )

    def evaluate_with_cohort_stats(
        self,
        cand_sig: BatchImageSignature,
        cohort: BatchCohortStats,
        *,
        cand_in_valid: bool = True,
        reference_sig: BatchImageSignature | None = None,
        style_reference_sig: BatchImageSignature | None = None,
    ) -> GateResult:
        """Evaluate one signature in O(1) against precomputed cohort statistics."""
        if not self.cfg.enabled:
            return GateResult(gate="batch_consistency", status="SKIPPED", hard_gate=False)

        peer_count = max(0, cohort.valid_count - (1 if cand_in_valid else 0))
        total_batch = 1 + peer_count
        has_ref = reference_sig is not None or style_reference_sig is not None
        if total_batch < self.cfg.min_batch_size and not has_ref:
            return GateResult(
                gate="batch_consistency",
                status="SKIPPED",
                reason_code="BATCH_TOO_SMALL",
                hard_gate=False,
                metrics={"batch_size": total_batch, "min_batch_size": self.cfg.min_batch_size},
                message=(
                    f"Small-batch protection: batch size {total_batch} < min_batch_size {self.cfg.min_batch_size} "
                    "and no reference image provided."
                ),
            )

        color_dist = 0.0
        color_z = 0.0
        if cohort.centroid_color is not None:
            color_dist = _bhattacharyya_distance(cand_sig.color_hist, cohort.centroid_color)
            if cohort.color_mad > 1e-6:
                color_z = (color_dist - cohort.color_med) / cohort.color_mad
        elif reference_sig is not None:
            color_dist = _bhattacharyya_distance(cand_sig.color_hist, reference_sig.color_hist)

        comp_dev = 0.0
        if peer_count > 0 and cohort.centroid_comp is not None:
            comp_dev = float(np.sum(np.abs(cand_sig.comp_sig - cohort.centroid_comp)) * 0.5)

        emb_status = cand_sig.embedding_status
        batch_emb_cosine: float | None = None
        ref_emb_cosine: float | None = None
        style_emb_cosine: float | None = None

        if cand_sig.embedding is None:
            if self.cfg.required:
                return GateResult(
                    gate="batch_consistency",
                    status="REJECT",
                    reason_code="MODEL_UNAVAILABLE",
                    hard_gate=True,
                    remediation="Provide a valid ONNX embedding model in gates.batch_consistency.model_path.",
                    message="Batch consistency embedding model unavailable while required=True.",
                )
        else:
            if cohort.emb_sum is not None:
                rem_count = cohort.emb_count - (1 if cand_in_valid else 0)
                if rem_count > 0:
                    peer_sum = cohort.emb_sum - cand_sig.embedding if cand_in_valid else cohort.emb_sum
                    centroid_emb = _l2_normalize(peer_sum / float(rem_count))
                    batch_emb_cosine = _cosine(cand_sig.embedding, centroid_emb)
            if reference_sig is not None and reference_sig.embedding is not None:
                ref_emb_cosine = _cosine(cand_sig.embedding, reference_sig.embedding)
            if style_reference_sig is not None and style_reference_sig.embedding is not None:
                style_emb_cosine = _cosine(cand_sig.embedding, style_reference_sig.embedding)

        return self._finalize_cohort_result(
            total_batch=total_batch,
            color_dist=color_dist,
            color_z=color_z,
            comp_dev=comp_dev,
            cand_sig=cand_sig,
            emb_status=emb_status,
            batch_emb_cosine=batch_emb_cosine,
            ref_emb_cosine=ref_emb_cosine,
            style_emb_cosine=style_emb_cosine,
        )

    def evaluate_cohort(
        self,
        signatures: Sequence[BatchImageSignature],
        *,
        valid_mask: Sequence[bool] | None = None,
        reference_sigs: Sequence[BatchImageSignature | None] | BatchImageSignature | None = None,
        style_reference_sig: BatchImageSignature | None = None,
    ) -> list[GateResult]:
        """Evaluate an entire cohort: exact leave-one-out for N<=16, O(N log N) cohort stats for N>16."""
        n = len(signatures)
        if n == 0:
            return []
        v_mask = list(valid_mask) if valid_mask is not None else [True] * n
        single_ref = reference_sigs if isinstance(reference_sigs, BatchImageSignature) else None

        def _ref_for(idx: int) -> BatchImageSignature | None:
            if single_ref is not None:
                return single_ref
            if isinstance(reference_sigs, Sequence) and idx < len(reference_sigs):
                return reference_sigs[idx]
            return None

        if n <= 16:
            return [
                self.evaluate_from_signature(
                    signatures[i],
                    peer_signatures=[signatures[j] for j in range(n) if j != i and v_mask[j]],
                    reference_sig=_ref_for(i),
                    style_reference_sig=style_reference_sig,
                )
                for i in range(n)
            ]

        valid_sigs = [signatures[i] for i in range(n) if v_mask[i]]
        cohort = self.precompute_cohort(valid_sigs, style_reference_sig=style_reference_sig)
        return [
            self.evaluate_with_cohort_stats(
                signatures[i],
                cohort,
                cand_in_valid=v_mask[i],
                reference_sig=_ref_for(i),
                style_reference_sig=style_reference_sig,
            )
            for i in range(n)
        ]


def evaluate_batch_consistency(
    images: Sequence[LoadedImage],
    cfg: BatchConsistencyGateConfig,
    *,
    embedding_encoder: Callable[[LoadedImage], np.ndarray] | None = None,
    reference: LoadedImage | None = None,
    style_reference: LoadedImage | None = None,
) -> list[GateResult]:
    """O(N) batch consistency evaluation helper across an entire sequence of images."""
    gate = BatchConsistencyGate(cfg, embedding_encoder=embedding_encoder)
    sigs = [gate.extract_signature(im, item_id=f"{i}:{im.path.name}") for i, im in enumerate(images)]
    ref_sig = gate.extract_signature(reference) if reference is not None else None
    style_sig = gate.extract_signature(style_reference) if style_reference is not None else None
    return gate.evaluate_cohort(sigs, reference_sigs=ref_sig, style_reference_sig=style_sig)
