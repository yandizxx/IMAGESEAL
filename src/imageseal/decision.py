"""Tri-state Decision Engine (PASS / REVIEW / REJECT) with fail-closed watermark enforcement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Sequence

from imageseal.gates_l1 import GateResult

if TYPE_CHECKING:
    from imageseal.policy import PolicyConfig

# Actionable remediation guidance mapped from deterministic reason codes
_REMEDIATION_MAP: dict[str, str] = {
    "NON_FINITE_PIXELS": "Check VAE fp16/bf16 precision (e.g. --no-half-vae) and reroll seed.",
    "RESOLUTION_TOO_LOW": "Increase generation resolution or enable upscaler/HiRes fix.",
    "ASPECT_RATIO_MISMATCH": "Adjust width/height to match target policy aspect_ratio.",
    "BLUR_TOO_LOW": "Increase sampling steps, CFG sharpness, or apply upscaling/sharpening.",
    "HIGHLIGHT_CLIP": "Lower CFG/exposure or adjust lighting prompt to prevent blown highlights.",
    "SHADOW_CRUSH": "Raise ambient/fill lighting in prompt to avoid crushed blacks.",
    "FLAT_FRAME": "VAE/sampler collapse detected; check precision/CFG and reroll with a new seed.",
    "EXCESSIVE_NOISE": "Increase sampling steps, lower CFG/noise injection, or apply upscaler/denoising.",
    "EXCESSIVE_BLOCKINESS": "Export at higher JPEG quality (>=90) or lossless PNG to eliminate 8x8 DCT blocking artifacts.",
    "PERIODIC_GRID_ARTIFACT": "Inspect for VAE upsampling checkerboard/grid patterns; switch upscaler or denoise pass.",
    "UNEXPECTED_BORDER": "Remove framing/poster keywords from prompt or add 'border, frame, letterbox' to negative prompt.",
    "COLLAGE_GRID": "Add 'collage, split screen, grid, triptych' to negative prompt and reroll.",
    "NEAR_DUPLICATE": "Change random seed or increase prompt/denoise diversity.",
    "MASK_LEAK": "Composite locked foreground alpha over generated background or tighten inpaint mask.",
    "EDGE_WHITE_FRINGE": "Erode cutout alpha by 1-2px or apply edge color decontamination.",
    "EDGE_DARK_FRINGE": "Check alpha premultiplication / matte removal to eliminate dark cutout halo.",
    "LOCAL_STRUCTURE_DRIFT": "Lower denoise strength or strengthen ControlNet/IP-Adapter structural lock.",
    "MEAN_STRUCTURE_DRIFT": "Reduce denoise strength to preserve reference structure.",
    "EMBEDDING_DRIFT": "Strengthen character/SKU reference adapter weight (IP-Adapter / LoRA) and reroll.",
    "DUPLICATE_IDENTITY_IN_FRAME": "Separate character face references/spatial regions to avoid intra-frame face cloning and reroll.",
    "CHARACTER_IDENTITY_MISMATCH": "Strengthen target character face reference / IP-Adapter / regional prompt binding and reroll.",
    "ALPHA_MISSING": "Export RGBA PNG with preserved alpha channel.",
    "EMPTY_ALPHA": "Foreground mask/cutout is empty; verify segmentation step.",
    "UNEXPECTED_TRANSPARENCY": "Flatten output onto an opaque background.",
    "DIRTY_ALPHA_EDGE": "Clean semi-transparent matte noise with alpha thresholding or matting refinement.",
    "DEAD_COLOR_CHANNEL": "Inspect VAE/color-space conversion pipeline for stuck RGB channel.",
    "SEVERE_COLOR_CAST": "Neutralize color-tint prompt terms or apply white-balance correction.",
    "MODEL_UNAVAILABLE": "Install optional dependency (e.g. 'imageseal[onnx]') and verify model_path.",
    "INFERENCE_ERROR": "Inspect ONNX runtime/model inputs and execution providers.",
    "OCR_ERROR": "Inspect RapidOCR installation and runtime logs.",
    "PLUGIN_ERROR": "Inspect plugin logs and optional runtime dependencies.",
    "PLUGIN_TIMEOUT": "Increase plugin_timeout_s or optimize slow optional plugin.",
    "DEPENDENCY_MISSING": "Install the required optional extra (e.g. 'imageseal[ocr]' or 'imageseal[onnx]').",
    "WATERMARK_CHECK_UNAVAILABLE": "Enable gates.text and install imageseal[ocr] to enforce watermark protection.",
    "JUDGE_UNAVAILABLE": "Configure vlm_judge.provider + API key env var (GEMINI_API_KEY / OPENAI_API_KEY) or inject an external vlm_judge callable.",
    "VLM_BUDGET_EXCEEDED": "Per-batch VLM call budget (max_vlm_calls) reached; review remaining items or raise max_vlm_calls.",
    "VLM_CIRCUIT_OPEN": "VLM circuit breaker tripped after consecutive upstream errors; verify API key, quota, and endpoint health.",
    "VLM_API_ERROR": "Inspect VLM API endpoint, network connectivity, model name, and JSON response format.",
    "IN_IMAGE_TEXT_GARBLED": "Regenerate with a text-capable model or inpaint/typeset the garbled in-image text.",
    "IN_IMAGE_TEXT_LOGIC_ERROR": "Fix the prompt wording or re-render/inpaint the logically inconsistent in-image text.",
    "PHYSICS_GRAVITY_CONTACT": "Fix floating/interpenetrating objects or unstable support contact via prompt/ControlNet and reroll.",
    "PHYSICS_ANATOMY_FUNCTION": "Fix extra/fused limbs, impossible joint angles, or broken object structure via inpainting or reroll.",
    "PHYSICS_LIGHTING_SHADOW": "Inspect conflicting shadow directions or mismatched light sources across subjects (manual review recommended).",
    "PHYSICS_PERSPECTIVE_REFLECTION": "Inspect warped vanishing points, broken straight lines, or mismatched mirror/water reflections.",
    "WATERMARK_DETECTED": "Add 'watermark, signature, logo, text' to negative prompt and reroll.",
    "UNEXPECTED_TEXT": "Add 'text, typography, letters, caption' to negative prompt and reroll.",
    "TEXT_EDGE_TRUNCATED": "Expand margin or re-layout typography so text is not clipped at image edge.",
    "ABNORMAL_TEXT_GARBLED": "Use a text-capable generator or inpaint/replace garbled text regions.",
    "EXCESSIVE_TEXT_AREA": "Reduce overlaid text density or add 'text, typography' to negative prompt.",
    "BATCH_COLOR_OUTLIER": "Align color palette or style LoRA weight with batch cohort anchor.",
    "BATCH_STYLE_OUTLIER": "Lock style reference adapter (IP-Adapter / LoRA) across the batch.",
    "BATCH_IDENTITY_DRIFT": "Strengthen identity/product reference adapter weight across the batch.",
    "BATCH_COMPOSITION_DEVIATION": "Inspect outlier framing/composition against the batch cohort.",
}

_NON_REROLL_CODES = frozenset(
    {
        "MODEL_UNAVAILABLE",
        "INFERENCE_ERROR",
        "OCR_ERROR",
        "MASK_MISSING",
        "MASK_OR_REF_MISSING",
        "REFERENCE_MISSING",
        "SYMLINK_NOT_ALLOWED",
        "INVALID_MASK",
        "MASK_DECODE_ERROR",
        "REF_DECODE_ERROR",
        "SIZE_MISMATCH",
        "PLUGIN_ERROR",
        "PLUGIN_TIMEOUT",
        "DEPENDENCY_MISSING",
        "WATERMARK_CHECK_UNAVAILABLE",
        "JUDGE_UNAVAILABLE",
        "VLM_API_ERROR",
    "VLM_BUDGET_EXCEEDED",
    "VLM_CIRCUIT_OPEN",
        "BATCH_TOO_SMALL",
    }
)


@dataclass(frozen=True)
class DecisionOutcome:
    """Structured tri-state decision combining Hard Gates and optional external-plugin Soft Scores."""

    status: Literal["PASS", "REVIEW", "REJECT"]
    quality_score: float | None
    confidence: float | None
    hard_gate_failed: bool
    triggered_rules: tuple[str, ...]
    reason_codes: tuple[str, ...]
    remediation_hints: tuple[str, ...]
    recommend_reroll: bool


class DecisionEngine:
    """Evaluates gate results into PASS / REVIEW / REJECT.

    Invariants:
    - Any hard gate REJECT forces overall REJECT and can NEVER be offset by soft scores.
    - Any explicit REJECT forces overall REJECT.
    - Fail-closed OCR guard: if `hard_gate_rules` mandates watermark protection
      (`forbid_corner_watermarks` or `require_watermark_free`) and `text` gate returns
      `SKIPPED` with `DEPENDENCY_MISSING`, route to `REVIEW` instead of silently passing.
    """

    def decide(
        self,
        results: Sequence[GateResult],
        policy: PolicyConfig | None = None,
    ) -> DecisionOutcome:
        triggered_rules: list[str] = []
        reason_codes: list[str] = []
        seen_codes: set[str] = set()
        remediation_hints: list[str] = []
        seen_hints: set[str] = set()

        hard_rules = policy.hard_gate_rules if policy is not None else {}
        review_rules = policy.review_rules if policy is not None else {}
        watermark_enforced = bool(
            hard_rules.get("forbid_corner_watermarks") or hard_rules.get("require_watermark_free")
        )

        soft_scores: list[float] = []
        confidences: list[float] = []
        has_reject = False
        has_review = False
        hard_gate_failed = False
        text_gate_checked = False

        for g in results:
            eff_status = g.status
            eff_hard = g.hard_gate
            code = g.reason_code or f"{g.gate.upper()}_{g.status}"

            # Fail-closed guard: never silently PASS when watermark enforcement is requested but OCR is missing
            if eff_status == "SKIPPED":
                if g.gate == "text" and watermark_enforced:
                    eff_status = "REVIEW"
                    eff_hard = False
                    text_gate_checked = True
                    if code != "DEPENDENCY_MISSING":
                        code = "WATERMARK_CHECK_UNAVAILABLE"
                else:
                    continue
            elif g.gate == "text":
                text_gate_checked = True

            # Honor active hard_gate_rules
            if eff_status in {"REVIEW", "REJECT"}:
                if code == "WATERMARK_DETECTED" and watermark_enforced:
                    eff_status = "REJECT"
                    eff_hard = True
                if code == "BATCH_COLOR_OUTLIER" and hard_rules.get("require_batch_color_coherence"):
                    eff_status = "REJECT"
                    eff_hard = True

            # Honor active review_rules
            if eff_status == "REVIEW":
                if (
                    code == "BATCH_COMPOSITION_DEVIATION"
                    and review_rules.get("composition_deviation_to_review") is False
                ):
                    eff_status = "PASS"

            if not eff_hard and g.score is not None and math.isfinite(float(g.score)):
                soft_scores.append(float(g.score))
            if g.confidence is not None and math.isfinite(float(g.confidence)):
                confidences.append(float(g.confidence))

            if eff_status in {"REJECT", "REVIEW"}:
                triggered_rules.append(g.gate)
                if code not in seen_codes:
                    seen_codes.add(code)
                    reason_codes.append(code)
                hint = g.remediation or _REMEDIATION_MAP.get(code, "")
                if hint and hint not in seen_hints:
                    seen_hints.add(hint)
                    remediation_hints.append(hint)
                sec_raw = g.metrics.get("secondary_reason_codes", ())
                sec_iter = sec_raw if isinstance(sec_raw, (list, tuple)) else ()
                for sec_code in sec_iter:
                    if sec_code not in seen_codes:
                        seen_codes.add(sec_code)
                        reason_codes.append(sec_code)
                    sec_hint = _REMEDIATION_MAP.get(sec_code, "")
                    if sec_hint and sec_hint not in seen_hints:
                        seen_hints.add(sec_hint)
                        remediation_hints.append(sec_hint)

            if eff_status == "REJECT":
                has_reject = True
                if eff_hard:
                    hard_gate_failed = True
            elif eff_status == "REVIEW":
                has_review = True

        if watermark_enforced and not text_gate_checked:
            has_review = True
            triggered_rules.append("text")
            if "WATERMARK_CHECK_UNAVAILABLE" not in seen_codes:
                seen_codes.add("WATERMARK_CHECK_UNAVAILABLE")
                reason_codes.append("WATERMARK_CHECK_UNAVAILABLE")
            hint = _REMEDIATION_MAP["WATERMARK_CHECK_UNAVAILABLE"]
            if hint not in seen_hints:
                seen_hints.add(hint)
                remediation_hints.append(hint)

        if has_reject:
            overall: Literal["PASS", "REVIEW", "REJECT"] = "REJECT"
        elif has_review:
            overall = "REVIEW"
        else:
            overall = "PASS"

        quality_score: float | None = round(sum(soft_scores) / len(soft_scores), 2) if soft_scores else None
        confidence = round(sum(confidences) / len(confidences), 4) if confidences else None

        recommend_reroll = (
            overall == "REJECT"
            and bool(reason_codes)
            and any(c not in _NON_REROLL_CODES for c in reason_codes)
        )

        return DecisionOutcome(
            status=overall,
            quality_score=quality_score,
            confidence=confidence,
            hard_gate_failed=hard_gate_failed,
            triggered_rules=tuple(triggered_rules),
            reason_codes=tuple(reason_codes),
            remediation_hints=tuple(remediation_hints),
            recommend_reroll=recommend_reroll,
        )


def extract_dimensions(results: Sequence[GateResult]) -> dict[str, Any]:
    """Return strictly separated evaluation dimensions (technical hygiene vs optional embedding similarity)."""
    tech_gates = {
        "preflight",
        "resolution",
        "blur",
        "clipping",
        "flat_frame",
        "noise",
        "border_collage",
        "transparent_bg",
        "color_cast",
        "blockiness",
        "spectral_grid",
        "mask_lock",
        "edge_fringe",
        "windowed_ssim",
    }
    tech_total = 0
    tech_pass = 0
    dims: dict[str, Any] = {
        "technical_quality": None,
        "entity_consistency": None,
    }
    for g in results:
        if g.status == "SKIPPED":
            continue
        if g.gate in tech_gates:
            tech_total += 1
            if g.status == "PASS":
                tech_pass += 1
        elif g.gate == "onnx_embedding" and dims["entity_consistency"] is None:
            if "cosine_similarity" in g.metrics:
                dims["entity_consistency"] = g.metrics["cosine_similarity"]
        elif g.gate == "face_identity" and dims["entity_consistency"] is None:
            cast_matches = g.metrics.get("cast_matches")
            if isinstance(cast_matches, dict) and cast_matches:
                cos_vals = [
                    float(m["cosine"])
                    for m in cast_matches.values()
                    if isinstance(m, dict) and m.get("cosine") is not None
                ]
                dims["entity_consistency"] = round(min(cos_vals), 4) if len(cos_vals) == len(cast_matches) else 0.0
            elif g.metrics.get("max_pair_cosine") is not None:
                dims["entity_consistency"] = round(max(0.0, 1.0 - float(g.metrics["max_pair_cosine"])), 4)

        elif g.gate == "vlm_judge":
            dims["semantic_quality"] = 1.0 if g.status == "PASS" else (0.5 if g.status == "REVIEW" else 0.0)

    if tech_total > 0:
        dims["technical_quality"] = round(tech_pass / float(tech_total), 4)
    return dims
