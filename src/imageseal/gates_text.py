"""Optional pluggable L2 Text & Watermark Gate (independent lazy OCR adapter).

Design guarantees:
- Zero mandatory OCR dependencies: `rapidocr_onnxruntime` is imported lazily only when enabled.
- Missing OCR backend produces explicit `DEPENDENCY_MISSING` with `pip install imageseal[ocr]`.
- Detects stock watermarks, corner watermark overlays, unexpected text, edge-truncated text,
  and low-confidence garbled AI text (routing uncertain findings to REVIEW).
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

from imageseal.gates_l1 import GateResult
from imageseal.io import LoadedImage
from imageseal.policy import TextGateConfig


@dataclass(frozen=True)
class OCRBox:
    """Single OCR detection in pixel coordinates."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    text: str
    confidence: float


def _is_garbled_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    alnum = sum(1 for ch in stripped if ch.isalnum())
    ratio = alnum / float(len(stripped))
    return ratio < 0.45 and len(stripped) >= 3


def _in_corner_zone(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
    frac: float,
) -> bool:
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    left = cx <= width * frac
    right = cx >= width * (1.0 - frac)
    top = cy <= height * frac
    bottom = cy >= height * (1.0 - frac)
    return (left or right) and (top or bottom)


class TextGate:
    """Pluggable L2 Text & Watermark Gate backed by optional RapidOCR or injectable OCR callable."""

    def __init__(
        self,
        cfg: TextGateConfig,
        ocr_engine: Callable[[LoadedImage], Sequence[OCRBox]] | None = None,
    ) -> None:
        self.cfg = cfg
        self._ocr_engine = ocr_engine
        self._rapidocr_instance: Any = None
        self._ocr_lock = threading.Lock()
        self._warned_missing_ocr = False

    def _run_rapidocr(self, img: LoadedImage) -> list[OCRBox]:
        with self._ocr_lock:
            if self._rapidocr_instance is None:
                from rapidocr_onnxruntime import RapidOCR

                self._rapidocr_instance = RapidOCR()
            engine = self._rapidocr_instance
        result, _ = engine(img.rgb)
        if not result:
            return []
        boxes: list[OCRBox] = []
        for item in result:
            poly, txt, conf = item[0], str(item[1]), float(item[2])
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            boxes.append(OCRBox(bbox=(min(xs), min(ys), max(xs), max(ys)), text=txt, confidence=conf))
        return boxes

    def evaluate(self, img: LoadedImage) -> GateResult:
        if not self.cfg.enabled:
            return GateResult(gate="text", status="SKIPPED", hard_gate=False)

        try:
            if self._ocr_engine is not None:
                boxes = list(self._ocr_engine(img))
            else:
                boxes = self._run_rapidocr(img)
        except ImportError:
            with self._ocr_lock:
                if not self._warned_missing_ocr:
                    sys.stderr.write(
                        "[imageseal] WARNING: gates.text is enabled but 'rapidocr-onnxruntime' is not installed; "
                        "failing closed to REVIEW/REJECT (install with: pip install imageseal[ocr]).\n"
                    )
                    self._warned_missing_ocr = True
            dep_status: Literal["PASS", "REVIEW", "REJECT", "SKIPPED"] = "REJECT" if self.cfg.required else "REVIEW"
            return GateResult(
                gate="text",
                status=dep_status,
                reason_code="DEPENDENCY_MISSING",
                hard_gate=self.cfg.required,
                remediation="Install optional OCR backend via: pip install imageseal[ocr]",
                message="Text gate requires rapidocr-onnxruntime (install with `pip install imageseal[ocr]`).",
            )
        except Exception as exc:
            err_status: Literal["PASS", "REVIEW", "REJECT", "SKIPPED"] = "REJECT" if self.cfg.required else "REVIEW"
            return GateResult(
                gate="text",
                status=err_status,
                reason_code="OCR_ERROR",
                hard_gate=self.cfg.required,
                remediation="Inspect OCR backend runtime logs or verify image format.",
                message=f"Text OCR runtime failed: {exc}",
            )

        filtered_low_conf = sum(1 for b in boxes if b.confidence < self.cfg.min_text_conf)
        boxes = [b for b in boxes if b.confidence >= self.cfg.min_text_conf]
        if not boxes:
            return GateResult(
                gate="text",
                status="PASS",
                hard_gate=False,
                metrics={
                    "text_box_count": 0,
                    "text_area_pct": 0.0,
                    "filtered_low_conf_boxes": filtered_low_conf,
                },
                message="No text or watermark detected.",
            )

        img_area = max(1.0, float(img.width * img.height))
        total_text_area = 0.0
        watermarks: list[str] = []
        truncated: list[str] = []
        garbled: list[str] = []
        max_wm_conf = 0.0
        max_conf = 0.0
        keywords = tuple(k.lower() for k in self.cfg.watermark_keywords)
        margin = float(self.cfg.edge_margin_px)

        for b in boxes:
            x1, y1, x2, y2 = b.bbox
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            total_text_area += area
            if b.confidence > max_conf:
                max_conf = b.confidence
            lower_txt = b.text.lower()

            is_kw = any(kw in lower_txt for kw in keywords)
            is_corner = self.cfg.detect_corner_watermark and _in_corner_zone(
                b.bbox, img.width, img.height, self.cfg.corner_zone_frac
            )
            if is_kw or is_corner:
                watermarks.append(b.text)
                if b.confidence > max_wm_conf:
                    max_wm_conf = b.confidence

            if x1 <= margin or y1 <= margin or x2 >= (img.width - margin) or y2 >= (img.height - margin):
                truncated.append(b.text)

            if (self.cfg.min_text_conf <= b.confidence < self.cfg.review_conf_low) or _is_garbled_text(b.text):
                garbled.append(b.text)

        text_area_pct = round(100.0 * total_text_area / img_area, 3)
        metrics: dict[str, Any] = {
            "text_box_count": len(boxes),
            "text_area_pct": text_area_pct,
            "watermark_hits": watermarks[:5],
            "truncated_hits": truncated[:5],
            "garbled_hits": garbled[:5],
            "max_confidence": round(max_conf, 4),
        }

        if watermarks:
            is_certain = max_wm_conf >= self.cfg.review_conf_low
            return GateResult(
                gate="text",
                status="REJECT" if is_certain else "REVIEW",
                reason_code="WATERMARK_DETECTED",
                hard_gate=is_certain,
                confidence=round(max_wm_conf, 4),
                metrics=metrics,
                remediation="Add 'watermark, signature, logo, text' to negative prompt and reroll.",
                message=f"Detected watermark/corner text ({watermarks[0]!r}, conf={max_wm_conf:.2f}).",
            )

        if self.cfg.forbid_all_text:
            is_certain = max_conf >= self.cfg.review_conf_low
            return GateResult(
                gate="text",
                status="REJECT" if is_certain else "REVIEW",
                reason_code="UNEXPECTED_TEXT",
                hard_gate=is_certain,
                confidence=round(max_conf, 4),
                metrics=metrics,
                remediation="Add 'text, letters, typography, captions' to negative prompt and reroll.",
                message=f"Detected unexpected text ({len(boxes)} region(s), max_conf={max_conf:.2f}).",
            )

        if truncated:
            return GateResult(
                gate="text",
                status="REVIEW",
                reason_code="TEXT_EDGE_TRUNCATED",
                hard_gate=False,
                confidence=round(max_conf, 4),
                metrics=metrics,
                remediation="Expand canvas/margin or adjust typography framing so text is not clipped at border.",
                message=f"Detected {len(truncated)} text box(es) clipped within {int(margin)}px of image edge.",
            )

        if garbled:
            return GateResult(
                gate="text",
                status="REVIEW",
                reason_code="ABNORMAL_TEXT_GARBLED",
                hard_gate=False,
                confidence=round(max_conf, 4),
                metrics=metrics,
                remediation="Use a text-capable model or inpaint/replace garbled AI text regions.",
                message=f"Detected {len(garbled)} low-confidence or garbled text region(s); flagged for review.",
            )

        if text_area_pct > self.cfg.max_text_area_pct:
            return GateResult(
                gate="text",
                status="REVIEW",
                reason_code="EXCESSIVE_TEXT_AREA",
                hard_gate=False,
                confidence=round(max_conf, 4),
                metrics=metrics,
                remediation="Reduce overlaid text density or regenerate cleaner composition.",
                message=f"Text covers {text_area_pct:.1f}% of image area (> {self.cfg.max_text_area_pct:.1f}%).",
            )

        return GateResult(
            gate="text",
            status="PASS",
            hard_gate=False,
            confidence=round(max_conf, 4),
            metrics=metrics,
            message=f"Text gate passed ({len(boxes)} clean text region(s)).",
        )
