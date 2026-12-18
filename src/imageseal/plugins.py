"""Lean Gate Plugin Architecture: deterministic L1/L2 pipeline + clean External Judge hook."""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from imageseal.gates_face import FaceIdentityGate
from imageseal.gates_l1 import (
    GateResult,
    check_blockiness,
    check_border_collage,
    check_color_cast,
    check_edge_fringe,
    check_exposure_clipping,
    check_flat_frame,
    check_mask_lock,
    check_noise,
    check_resolution_and_aspect,
    check_sharpness_blur,
    check_spectral_grid,
    check_transparent_bg,
    check_windowed_ssim,
)
from imageseal.gates_l2 import ONNXEmbeddingGate
from imageseal.gates_text import TextGate
from imageseal.io import LoadedImage
from imageseal.policy import PolicyConfig

logger = logging.getLogger("imageseal.plugins")

_TIER_ORDER = {"L1": 0, "L2": 1, "L3": 2}


@dataclass
class EvalContext:
    """Shared per-image evaluation context passed to built-in gates and external VLM/Judge plugins."""

    candidate: LoadedImage
    policy: PolicyConfig
    cand_luma: np.ndarray
    reference: LoadedImage | None = None
    ref_luma: np.ndarray | None = None
    mask: np.ndarray | None = None
    prompt: str | None = None
    l2_gate: ONNXEmbeddingGate | None = None
    face_identity_gate: FaceIdentityGate | None = None
    cast_references: Mapping[str, LoadedImage] | None = None
    ref_decode_err: str | None = None
    mask_err_code: str | None = None
    mask_err_msg: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class GatePlugin(Protocol):
    """Protocol for built-in gates and external VLM / specialist-model QA judges."""

    @property
    def name(self) -> str: ...
    @property
    def tier(self) -> Literal["L1", "L2", "L3"]: ...
    @property
    def hard_gate(self) -> bool: ...

    def evaluate(self, ctx: EvalContext) -> GateResult | None: ...


@dataclass(frozen=True)
class FunctionGatePlugin:
    """Lightweight adapter turning any callable `(EvalContext) -> GateResult | None` into a GatePlugin."""

    name: str
    tier: Literal["L1", "L2", "L3"]
    hard_gate: bool
    fn: Callable[[EvalContext], GateResult | None]

    def evaluate(self, ctx: EvalContext) -> GateResult | None:
        return self.fn(ctx)


class GateRegistry:
    """Ordered, fault-isolated registry of GatePlugins (L1 -> L2 -> L3)."""

    def __init__(self) -> None:
        self._plugins: dict[str, GatePlugin] = {}

    def register(self, plugin: GatePlugin, *, replace: bool = False) -> None:
        existing = self._plugins.get(plugin.name)
        is_default_vlm_slot = existing is not None and getattr(existing, "fn", None) is _eval_vlm_judge
        if existing is not None and not replace and not is_default_vlm_slot:
            raise ValueError(
                f"Gate plugin '{plugin.name}' is already registered; pass replace=True to override."
            )
        self._plugins[plugin.name] = plugin

    def unregister(self, name: str) -> None:
        self._plugins.pop(name, None)

    def get(self, name: str) -> GatePlugin | None:
        return self._plugins.get(name)

    def list_plugins(self, tier: str | None = None) -> list[GatePlugin]:
        items = list(self._plugins.values())
        if tier is not None:
            items = [p for p in items if p.tier == tier]
        return sorted(items, key=lambda p: _TIER_ORDER.get(p.tier, 99))

    @staticmethod
    def _effective_hard_gate(plugin: GatePlugin, ctx: EvalContext) -> bool:
        if plugin.hard_gate:
            return True
        gate_cfg = getattr(ctx.policy, plugin.name, None)
        return bool(getattr(gate_cfg, "required", False) or getattr(gate_cfg, "hard_reject", False))

    def run_all(
        self,
        ctx: EvalContext,
        *,
        timeout_s: float | None = None,
        tiers: Sequence[str] | None = None,
    ) -> list[GateResult]:
        """Execute registered plugins (optionally filtered by tiers) in tier order with fault isolation."""
        results: list[GateResult] = []
        seen_names: set[str] = set()
        raw_timeout = timeout_s if timeout_s is not None else ctx.extra.get("plugin_timeout_s")
        eff_timeout = float(raw_timeout) if raw_timeout is not None and float(raw_timeout) > 0 else None
        tier_filter = set(tiers) if tiers is not None else None
        l3_boundary_checked = False
        for plugin in self.list_plugins():
            if tier_filter is not None and plugin.tier not in tier_filter:
                continue
            if plugin.tier == "L3" and not l3_boundary_checked:
                l3_boundary_checked = True
                ctx.extra["prior_hard_reject"] = bool(ctx.extra.get("prior_hard_reject", False)) or any(
                    r.status == "REJECT" for r in results
                )
            eff_hard = self._effective_hard_gate(plugin, ctx)
            try:
                if eff_timeout is not None:
                    box: list[Any] = []
                    err_box: list[BaseException] = []

                    def _target(p: GatePlugin = plugin) -> None:
                        try:
                            box.append(p.evaluate(ctx))
                        except BaseException as exc:  # pragma: no cover
                            err_box.append(exc)

                    t = threading.Thread(target=_target, daemon=True)
                    t.start()
                    t.join(eff_timeout)
                    if t.is_alive():
                        raise TimeoutError(f"Plugin '{plugin.name}' timed out after {eff_timeout:.2f}s")
                    if err_box:
                        raise err_box[0]
                    res = box[0] if box else None
                else:
                    res = plugin.evaluate(ctx)
            except TimeoutError as exc:
                msg = (
                    f"Plugin '{plugin.name}' timed out after {eff_timeout:.2f}s"
                    if eff_timeout is not None
                    else f"Plugin '{plugin.name}' timed out: {exc}"
                )
                logger.warning("%s", msg)
                res = GateResult(
                    gate=plugin.name,
                    status="REJECT" if eff_hard else "REVIEW",
                    reason_code="PLUGIN_TIMEOUT",
                    hard_gate=eff_hard,
                    message=msg,
                )
            except Exception as exc:
                logger.warning("Gate plugin '%s' raised %s: %s", plugin.name, type(exc).__name__, exc)
                res = GateResult(
                    gate=plugin.name,
                    status="REJECT" if eff_hard else "REVIEW",
                    reason_code="PLUGIN_ERROR",
                    hard_gate=eff_hard,
                    message=f"Plugin '{plugin.name}' failed: {exc}",
                )
            if res is not None:
                if res.gate in seen_names:
                    logger.warning("Duplicate gate result name '%s' ignored to prevent overwrite", res.gate)
                    continue
                seen_names.add(res.gate)
                results.append(res)
        return results


# --- Built-in L1 & L2 plugin wrappers ---


def _eval_preflight(ctx: EvalContext) -> GateResult | None:
    if ctx.candidate.nan_pixel_count > 0:
        return GateResult(
            gate="preflight",
            status="REJECT",
            reason_code="NON_FINITE_PIXELS",
            metrics={"nan_pixel_count": ctx.candidate.nan_pixel_count},
            message=f"Detected {ctx.candidate.nan_pixel_count} non-finite (NaN/Inf) pixels in input tensor/float image",
            hard_gate=True,
        )
    return None


def _eval_resolution(ctx: EvalContext) -> GateResult:
    return check_resolution_and_aspect(ctx.candidate, ctx.policy.resolution)


def _eval_blur(ctx: EvalContext) -> GateResult:
    if ctx.policy.blur.enabled and ctx.policy.blur.scope == "locked_only" and ctx.mask_err_code is not None:
        return GateResult(
            gate="blur",
            status="REJECT",
            reason_code=ctx.mask_err_code,
            metrics={"scope": "locked_only"},
            message=ctx.mask_err_msg or "Mask load failed for locked_only blur check",
        )
    return check_sharpness_blur(ctx.candidate, ctx.policy.blur, mask=ctx.mask, luma=ctx.cand_luma)


def _eval_clipping(ctx: EvalContext) -> GateResult:
    if ctx.policy.clipping.enabled and ctx.policy.clipping.scope == "locked_only" and ctx.mask_err_code is not None:
        return GateResult(
            gate="clipping",
            status="REJECT",
            reason_code=ctx.mask_err_code,
            metrics={"scope": "locked_only"},
            message=ctx.mask_err_msg or "Mask load failed for locked_only clipping check",
        )
    return check_exposure_clipping(ctx.candidate, ctx.policy.clipping, mask=ctx.mask)


def _eval_flat_frame(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.flat_frame.enabled:
        return None
    return check_flat_frame(ctx.candidate, ctx.policy.flat_frame, luma=ctx.cand_luma)


def _eval_noise(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.noise.enabled:
        return None
    return check_noise(ctx.candidate, ctx.policy.noise, luma=ctx.cand_luma)


def _eval_border_collage(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.border_collage.enabled:
        return None
    return check_border_collage(ctx.candidate, ctx.policy.border_collage, luma=ctx.cand_luma)


def _eval_transparent_bg(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.transparent_bg.enabled:
        return None
    return check_transparent_bg(ctx.candidate, ctx.policy.transparent_bg)


def _eval_color_cast(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.color_cast.enabled:
        return None
    return check_color_cast(ctx.candidate, ctx.policy.color_cast)


def _eval_blockiness(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.blockiness.enabled:
        return None
    return check_blockiness(ctx.candidate, ctx.policy.blockiness, luma=ctx.cand_luma)


def _eval_spectral_grid(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.spectral_grid.enabled:
        return None
    return check_spectral_grid(ctx.candidate, ctx.policy.spectral_grid, luma=ctx.cand_luma)


def _eval_mask_lock(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.mask_lock.enabled:
        return None
    if ctx.ref_decode_err is not None:
        return GateResult(gate="mask_lock", status="REJECT", reason_code="REF_DECODE_ERROR", message=ctx.ref_decode_err)
    if ctx.mask_err_code is not None:
        return GateResult(
            gate="mask_lock",
            status="REJECT",
            reason_code=ctx.mask_err_code,
            message=ctx.mask_err_msg or "Mask load failed",
        )
    if ctx.reference is None or ctx.mask is None:
        return GateResult(
            gate="mask_lock",
            status="REJECT",
            reason_code="MASK_OR_REF_MISSING",
            message="mask_lock enabled in policy but reference or mask is missing",
        )
    return check_mask_lock(ctx.candidate, ctx.reference, ctx.mask, ctx.policy.mask_lock)


def _eval_edge_fringe(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.edge_fringe.enabled:
        return None
    if ctx.mask_err_code is not None:
        return GateResult(
            gate="edge_fringe",
            status="REJECT",
            reason_code=ctx.mask_err_code,
            message=ctx.mask_err_msg or "Mask load failed",
        )
    if ctx.mask is None:
        return GateResult(
            gate="edge_fringe",
            status="REJECT",
            reason_code="MASK_MISSING",
            message="edge_fringe enabled in policy but mask is missing",
        )
    return check_edge_fringe(ctx.candidate, ctx.mask, ctx.policy.edge_fringe)


def _eval_windowed_ssim(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.windowed_ssim.enabled:
        return None
    if ctx.ref_decode_err is not None:
        return GateResult(gate="windowed_ssim", status="REJECT", reason_code="REF_DECODE_ERROR", message=ctx.ref_decode_err)
    if ctx.mask_err_code is not None:
        return GateResult(
            gate="windowed_ssim",
            status="REJECT",
            reason_code=ctx.mask_err_code,
            message=ctx.mask_err_msg or "Mask load failed",
        )
    if ctx.reference is None:
        return GateResult(
            gate="windowed_ssim",
            status="REJECT",
            reason_code="REFERENCE_MISSING",
            message="windowed_ssim enabled in policy but reference is missing",
        )
    return check_windowed_ssim(
        ctx.candidate,
        ctx.reference,
        ctx.policy.windowed_ssim,
        mask=ctx.mask,
        luma_c=ctx.cand_luma,
        luma_r=ctx.ref_luma,
    )


def _eval_onnx_embedding(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.onnx_embedding.enabled:
        return None
    if ctx.ref_decode_err is not None:
        return GateResult(gate="onnx_embedding", status="REJECT", reason_code="REF_DECODE_ERROR", message=ctx.ref_decode_err)
    if ctx.reference is None:
        if not ctx.policy.onnx_embedding.required:
            sys.stderr.write(
                "[imageseal] WARNING: onnx_embedding enabled without reference image; "
                "routing to REVIEW (fail-closed).\n"
            )
        return GateResult(
            gate="onnx_embedding",
            status="REJECT" if ctx.policy.onnx_embedding.required else "REVIEW",
            reason_code="REFERENCE_MISSING",
            hard_gate=ctx.policy.onnx_embedding.required,
            message="onnx_embedding enabled in policy but reference image is missing",
        )
    gate = ctx.l2_gate if ctx.l2_gate is not None else ONNXEmbeddingGate(ctx.policy.onnx_embedding)
    return gate.evaluate(ctx.candidate, ctx.reference)


def _eval_face_identity(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.face_identity.enabled:
        return None
    gate = (
        ctx.face_identity_gate
        if ctx.face_identity_gate is not None
        else FaceIdentityGate(ctx.policy.face_identity)
    )
    return gate.evaluate(ctx.candidate, cast_references=ctx.cast_references)


def _eval_text(ctx: EvalContext) -> GateResult | None:
    if not ctx.policy.text.enabled:
        return None
    gate = ctx.extra.get("text_gate")
    if gate is None:
        gate = TextGate(ctx.policy.text)
    return gate.evaluate(ctx.candidate)


def _eval_vlm_judge(ctx: EvalContext) -> GateResult | None:
    judge_fn = ctx.extra.get("vlm_judge")
    if not ctx.policy.vlm_judge.enabled and judge_fn is None:
        return None
    if ctx.policy.vlm_judge.skip_if_l1_rejected and ctx.extra.get("prior_hard_reject"):
        return GateResult(
            gate="vlm_judge",
            status="SKIPPED",
            reason_code="PRIOR_HARD_GATE_REJECT",
            hard_gate=False,
            message="Skipped VLM judge because an earlier L1/L2 hard gate already rejected this image",
        )
    if judge_fn is None:
        sys.stderr.write(
            "[imageseal] WARNING: gates.vlm_judge is enabled with provider='none' and no VLM/Judge hook was injected; "
            "failing closed with JUDGE_UNAVAILABLE.\n"
        )
        return GateResult(
            gate="vlm_judge",
            status="REJECT" if ctx.policy.vlm_judge.required else "REVIEW",
            reason_code="JUDGE_UNAVAILABLE",
            hard_gate=ctx.policy.vlm_judge.required,
            remediation=(
                "Pass --vlm-provider gemini|openai_compat (or set gates.vlm_judge.provider in YAML) "
                "and export GEMINI_API_KEY/OPENAI_API_KEY, or inject a Python callable via register_vlm_judge() / evaluate_batch(..., vlm_judge=...)."
            ),
            message="VLM judge is enabled in policy (provider='none') and no judge callable was injected.",
        )
    return judge_fn(ctx)


def register_vlm_judge(
    registry: GateRegistry,
    judge_fn: Callable[[EvalContext], GateResult],
    *,
    hard_gate: bool = True,
) -> GateRegistry:
    """Register an external VLM / specialist semantic judge callable on a GateRegistry (honoring L1/L2/dedup short-circuit)."""
    def _wrapped_vlm_judge(ctx: EvalContext) -> GateResult:
        if ctx.policy.vlm_judge.skip_if_l1_rejected and ctx.extra.get("prior_hard_reject"):
            return GateResult(
                gate="vlm_judge",
                status="SKIPPED",
                reason_code="PRIOR_HARD_GATE_REJECT",
                hard_gate=False,
                message="Skipped VLM judge because an earlier L1/L2/dedup gate already rejected this image",
            )
        return judge_fn(ctx)

    registry.register(FunctionGatePlugin(name="vlm_judge", tier="L3", hard_gate=hard_gate, fn=_wrapped_vlm_judge), replace=True)
    return registry


def build_default_registry() -> GateRegistry:
    """Create a GateRegistry pre-populated with Imageseal's deterministic L1 and optional L2 gates."""
    reg = GateRegistry()
    for name, fn in (
        ("preflight", _eval_preflight),
        ("resolution", _eval_resolution),
        ("blur", _eval_blur),
        ("clipping", _eval_clipping),
        ("flat_frame", _eval_flat_frame),
        ("noise", _eval_noise),
        ("border_collage", _eval_border_collage),
        ("transparent_bg", _eval_transparent_bg),
        ("color_cast", _eval_color_cast),
        ("blockiness", _eval_blockiness),
        ("mask_lock", _eval_mask_lock),
        ("edge_fringe", _eval_edge_fringe),
        ("windowed_ssim", _eval_windowed_ssim),
    ):
        reg.register(FunctionGatePlugin(name=name, tier="L1", hard_gate=True, fn=fn))

    reg.register(FunctionGatePlugin(name="spectral_grid", tier="L1", hard_gate=False, fn=_eval_spectral_grid))
    reg.register(FunctionGatePlugin(name="onnx_embedding", tier="L2", hard_gate=True, fn=_eval_onnx_embedding))
    reg.register(FunctionGatePlugin(name="face_identity", tier="L2", hard_gate=False, fn=_eval_face_identity))
    reg.register(FunctionGatePlugin(name="text", tier="L2", hard_gate=False, fn=_eval_text))
    reg.register(FunctionGatePlugin(name="vlm_judge", tier="L3", hard_gate=False, fn=_eval_vlm_judge))
    return reg
