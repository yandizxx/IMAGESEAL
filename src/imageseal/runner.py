"""Batch QA runner: plugin pipeline, tri-state DecisionEngine, parallel workers, mirror routing, and streaming manifest."""

from __future__ import annotations

import json
import os
import shutil
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from imageseal import __version__
from imageseal.decision import DecisionEngine, extract_dimensions
from imageseal.dedup import BatchDeduplicator, DedupSignature
from imageseal.gates_batch import BatchConsistencyGate, BatchImageSignature
from imageseal.gates_face import FaceIdentityGate
from imageseal.gates_l1 import GateResult, _rgb_to_luma
from imageseal.gates_l2 import ONNXEmbeddingGate
from imageseal.gates_text import TextGate
from imageseal.gates_vlm import VLMJudge
from imageseal.io import (
    DEFAULT_MAX_IMAGE_BYTES,
    SUPPORTED_EXTENSIONS,
    ImageDecodeError,
    LoadedImage,
    PathSecurityError,
    SizeMismatchError,
    load_alpha_mask,
    load_image_srgb,
    validate_safe_path,
)
from imageseal.io import atomic_write_text as _atomic_write_text
from imageseal.io import check_no_symlink_in_path as _check_no_symlink_in_path
from imageseal.plugins import EvalContext, GateRegistry, _eval_vlm_judge, build_default_registry
from imageseal.policy import PolicyConfig, PolicyError

SCHEMA_VERSION = "1.0"
_VALID_ROUTE_MODES = frozenset({"copy", "move", "symlink", "none"})

_FIX_CONFIG_CODES = frozenset(
    {
        "MODEL_UNAVAILABLE",
        "INFERENCE_ERROR",
        "OCR_ERROR",
        "DEPENDENCY_MISSING",
        "JUDGE_UNAVAILABLE",
        "VLM_API_ERROR",
        "VLM_BUDGET_EXCEEDED",
        "VLM_CIRCUIT_OPEN",
        "WATERMARK_CHECK_UNAVAILABLE",
        "PLUGIN_ERROR",
        "PLUGIN_TIMEOUT",
        "MASK_MISSING",
        "MASK_OR_REF_MISSING",
        "REFERENCE_MISSING",
    }
)
_FIX_INPUT_CODES = frozenset(
    {
        "SYMLINK_NOT_ALLOWED",
        "INVALID_MASK",
        "MASK_DECODE_ERROR",
        "REF_DECODE_ERROR",
        "SIZE_MISMATCH",
    }
)


@dataclass(frozen=True)
class BatchEvalResult:
    """In-memory batch QA evaluation result (zero disk I/O, ready for ComfyUI / API backends)."""

    total: int
    passed: int
    rejected: int
    passed_indices: list[int]
    rejected_indices: list[int]
    results: tuple[dict[str, Any], ...] = ()
    reviewed: int = 0
    reviewed_indices: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class BatchSummary:
    total: int
    passed: int
    rejected: int
    passed_indices: list[int]
    rejected_indices: list[int]
    report_path: Path
    manifest_path: Path
    results: tuple[dict[str, Any], ...] = ()
    reviewed: int = 0
    reviewed_indices: list[int] = field(default_factory=list)


def _is_under_dir(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _collect_inputs(
    input_path: Path,
    recursive: bool = False,
    exclude_dir: Path | None = None,
) -> list[Path]:
    if input_path.is_file() or input_path.is_symlink():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    exclude_resolved = exclude_dir.resolve() if exclude_dir is not None else None
    iterator = input_path.rglob("*") if recursive else input_path.iterdir()
    files: list[Path] = []
    for p in sorted(iterator):
        if exclude_resolved is not None and _is_under_dir(p.parent if p.is_symlink() else p, exclude_resolved):
            continue
        if (p.is_file() or p.is_symlink()) and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(p)
    if not files:
        raise FileNotFoundError(f"No supported images found in: {input_path}")
    return files


def _build_dir_index(
    directory: Path, recursive: bool = False
) -> tuple[dict[str, Path], dict[str, Path], dict[str, Path], dict[str, Path]]:
    """Build O(1) case-insensitive relative-path, relative-stem, name, and stem lookup maps (refusing symlinks)."""
    by_rel: dict[str, Path] = {}
    by_rel_stem: dict[str, Path] = {}
    by_name: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    iterator = directory.rglob("*") if recursive else directory.iterdir()
    for p in sorted(iterator):
        if p.is_symlink():
            continue
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            rel_p = p.relative_to(directory)
            rel_key = rel_p.as_posix().lower()
            rel_stem_key = rel_p.with_suffix("").as_posix().lower()
            by_rel.setdefault(rel_key, p)
            by_rel_stem.setdefault(rel_stem_key, p)
            by_name.setdefault(p.name.lower(), p)
            by_stem.setdefault(p.stem.lower(), p)
    return by_rel, by_rel_stem, by_name, by_stem


def _resolve_paired_file(
    candidate: Path,
    rel_path: Path,
    single_or_dir: Path | None,
    dir_index: tuple[dict[str, Path], dict[str, Path], dict[str, Path], dict[str, Path]] | None = None,
) -> Path | None:
    if single_or_dir is None:
        return None
    if single_or_dir.is_file():
        return single_or_dir
    if dir_index is not None:
        by_rel, by_rel_stem, by_name, by_stem = dir_index
        hit = by_rel.get(rel_path.as_posix().lower())
        if hit is not None:
            return hit
        rel_stem = rel_path.with_suffix("").as_posix().lower()
        hit = by_rel_stem.get(rel_stem)
        if hit is not None:
            return hit
        hit = by_name.get(candidate.name.lower())
        if hit is not None:
            return hit
        return by_stem.get(candidate.stem.lower())
    return None


def _route_file(
    src: Path,
    dst_dir: Path,
    other_dirs: Sequence[Path],
    mode: Literal["copy", "move", "symlink", "none"],
    rel_path: Path,
) -> str | None:
    if mode == "none":
        return None
    dst = dst_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_res = src.resolve()

    if mode == "symlink":
        already_in_place = dst.is_symlink() and dst.resolve() == src_res
    else:
        already_in_place = (not dst.is_symlink()) and dst.exists() and dst.resolve() == src_res
    if not already_in_place:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if mode == "copy":
            shutil.copy2(src, dst, follow_symlinks=False)
        elif mode == "move":
            shutil.move(str(src), str(dst))
        elif mode == "symlink":
            try:
                os.symlink(src_res, dst)
            except OSError as exc:
                raise OSError(
                    f"Failed to create symlink {dst} -> {src} ({exc}). "
                    "On Windows, enable Developer Mode / Administrator privileges or use --route copy."
                ) from exc

    dst_res = dst.resolve()
    for opp in other_dirs:
        stale = opp / rel_path
        if stale.is_symlink():
            if stale != dst:
                stale.unlink()
        elif stale.exists():
            stale_res = stale.resolve()
            if stale_res != dst_res and stale_res != src_res:
                stale.unlink()
    return str(dst)


def _classify_manifest_action(reason_codes: Sequence[str], status: str = "REJECT") -> str:
    """Distinguish retriable generation defects ('reroll'), manual 'review', and config/input errors."""
    if reason_codes and any(code in _FIX_CONFIG_CODES for code in reason_codes):
        return "fix_config"
    if status == "REVIEW":
        return "review"
    if not reason_codes:
        return "reroll"
    if all(code in _FIX_INPUT_CODES for code in reason_codes):
        return "fix_input"
    return "reroll"


def _build_shared_gate_extra(policy: PolicyConfig) -> dict[str, Any]:
    """Instantiate enabled optional L2/L3 gates once per batch so heavy weights are never reloaded per image."""
    extra: dict[str, Any] = {}
    if policy.batch_consistency.enabled:
        extra["defer_batch_consistency"] = True
    if policy.text.enabled:
        extra["text_gate"] = TextGate(policy.text)
    return extra


def _resolve_vlm_judge(policy: PolicyConfig, vlm_judge: Any) -> Any:
    if vlm_judge is not None:
        return vlm_judge
    if policy.vlm_judge.enabled and policy.vlm_judge.provider != "none":
        return VLMJudge(policy.vlm_judge)
    return None


def _init_l2_gate(policy: PolicyConfig) -> ONNXEmbeddingGate:
    l2_gate = ONNXEmbeddingGate(policy.onnx_embedding)
    if policy.onnx_embedding.enabled and policy.onnx_embedding.required and l2_gate._load_error is not None:
        raise PolicyError(l2_gate._load_error)
    return l2_gate


def _init_face_identity_gate(policy: PolicyConfig) -> FaceIdentityGate | None:
    cfg = policy.face_identity
    if not cfg.enabled:
        return None
    for label, raw_path in (
        ("face_identity.detector_model_path", cfg.detector_model_path),
        ("face_identity.recognizer_model_path", cfg.recognizer_model_path),
    ):
        if raw_path:
            mp = Path(raw_path)
            if ".." in mp.parts:
                raise PolicyError(f"{label} must not contain '..': {raw_path}")
            _check_no_symlink_in_path(mp)
    gate = FaceIdentityGate(cfg)
    if cfg.required and gate._load_error is not None:
        raise PolicyError(gate._load_error)
    return gate


def _validate_aux_path(p: Path | None, label: str) -> None:
    if p is None:
        return
    if not p.exists() and not p.is_symlink():
        raise FileNotFoundError(f"{label} path not found: {p}")
    _check_no_symlink_in_path(p)
    validate_safe_path(p, base_dir=p.parent, allow_symlinks=False)


def _map_workers(fn: Any, items: Sequence[Any], workers: int) -> list[Any]:
    if workers > 1 and len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            return list(pool.map(fn, items))
    return [fn(it) for it in items]



def _summarize_vlm_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, int] | None:
    calls = 0
    skipped_by_prefilter = 0
    blocked_by_guardrail = 0
    total_tokens = 0
    saw_vlm = False
    for rec in records:
        for g in rec.get("gates", ()):
            if g.get("gate") != "vlm_judge":
                continue
            saw_vlm = True
            st = g.get("status")
            rc = g.get("reason_code")
            metrics = g.get("metrics") or {}
            if st == "SKIPPED" and rc == "PRIOR_HARD_GATE_REJECT":
                skipped_by_prefilter += 1
            elif rc in {"VLM_BUDGET_EXCEEDED", "VLM_CIRCUIT_OPEN"}:
                blocked_by_guardrail += 1
            elif st != "SKIPPED" and rc != "JUDGE_UNAVAILABLE":
                calls += 1
                usage = metrics.get("token_usage")
                if isinstance(usage, dict) and isinstance(usage.get("total_tokens"), int):
                    total_tokens += int(usage["total_tokens"])
    if not saw_vlm:
        return None
    return {
        "calls": calls,
        "skipped_by_prefilter": skipped_by_prefilter,
        "blocked_by_guardrail": blocked_by_guardrail,
        "total_tokens": total_tokens,
    }


def _build_eval_record(
    batch_idx: int,
    file_name: str,
    decision: Any,
    gate_results: Sequence[GateResult],
    icc_converted: bool | None,
    icc_status: str,
    fmt: str | None,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "batch_index": batch_idx,
        "file": file_name,
        **(extra or {}),
        "status": decision.status,
        "action": "pass" if decision.status == "PASS" else _classify_manifest_action(decision.reason_codes, decision.status),
        "reason_codes": list(decision.reason_codes),
        "triggered_rules": list(decision.triggered_rules),
        "quality_score": decision.quality_score,
        "confidence": decision.confidence,
        "hard_gate_failed": decision.hard_gate_failed,
        "remediation_hints": list(decision.remediation_hints),
        "recommend_reroll": decision.recommend_reroll,
        "dimensions": extract_dimensions(gate_results),
        "icc_converted": icc_converted,
        "icc_status": icc_status,
        "format": fmt,
        "gates": [g.to_dict() for g in gate_results],
    }
    return rec


def evaluate_image(
    candidate: LoadedImage,
    policy: PolicyConfig,
    reference: LoadedImage | None = None,
    mask: np.ndarray | None = None,
    l2_gate: ONNXEmbeddingGate | None = None,
    *,
    face_identity_gate: FaceIdentityGate | None = None,
    cast_references: Mapping[str, LoadedImage] | None = None,
    ref_decode_err: str | None = None,
    mask_err_code: str | None = None,
    mask_err_msg: str | None = None,
    ref_luma: np.ndarray | None = None,
    prompt: str | None = None,
    registry: GateRegistry | None = None,
    extra: dict[str, Any] | None = None,
    vlm_judge: Any = None,
    tiers: Sequence[str] | None = None,
) -> list[GateResult]:
    """Pure in-memory QA evaluation of a single LoadedImage through the GatePlugin pipeline."""
    reg = registry if registry is not None else build_default_registry()
    effective_vlm = _resolve_vlm_judge(policy, vlm_judge)
    cand_luma = _rgb_to_luma(candidate.rgb)
    ctx = EvalContext(
        candidate=candidate,
        policy=policy,
        cand_luma=cand_luma,
        reference=reference,
        ref_luma=ref_luma,
        mask=mask,
        prompt=prompt,
        l2_gate=l2_gate,
        face_identity_gate=face_identity_gate,
        cast_references=cast_references,
        ref_decode_err=ref_decode_err,
        mask_err_code=mask_err_code,
        mask_err_msg=mask_err_msg,
        extra={**(extra or {}), **({"vlm_judge": effective_vlm} if effective_vlm is not None else {})},
    )
    return reg.run_all(ctx, tiers=tiers)


def evaluate_batch(
    candidates: Sequence[LoadedImage],
    policy: PolicyConfig,
    references: Sequence[LoadedImage | None] | LoadedImage | None = None,
    masks: Sequence[np.ndarray | None] | np.ndarray | None = None,
    *,
    prompts: Sequence[str | None] | str | None = None,
    workers: int = 1,
    registry: GateRegistry | None = None,
    vlm_judge: Any = None,
    cast_references: Mapping[str, LoadedImage] | None = None,
    face_identity_gate: FaceIdentityGate | None = None,
) -> BatchEvalResult:
    """Pure in-memory batch QA evaluation (plugin pipeline + tri-state DecisionEngine + optional concurrency)."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if not candidates:
        return BatchEvalResult(
            total=0, passed=0, rejected=0, passed_indices=[], rejected_indices=[], results=(), reviewed=0, reviewed_indices=[]
        )

    if cast_references and not policy.face_identity.enabled:
        raise PolicyError(
            "cast_references was provided, but policy.gates.face_identity.enabled is false. "
            "Use a policy with face_identity enabled (e.g. multi_person_story_qa) or enable it in YAML."
        )
    l2_gate = _init_l2_gate(policy)
    face_gate = face_identity_gate if face_identity_gate is not None else _init_face_identity_gate(policy)
    effective_vlm_judge = _resolve_vlm_judge(policy, vlm_judge)

    reg = registry if registry is not None else build_default_registry()
    engine = DecisionEngine()
    shared_extra = _build_shared_gate_extra(policy)

    single_ref = references if isinstance(references, LoadedImage) else None
    single_ref_luma = _rgb_to_luma(single_ref.rgb) if single_ref is not None else None
    single_mask = masks if isinstance(masks, np.ndarray) else None
    single_prompt = prompts if isinstance(prompts, str) else None

    def _eval_one(idx: int) -> list[GateResult]:
        cand_img = candidates[idx]
        ref_img = (
            single_ref
            if single_ref is not None
            else (references[idx] if isinstance(references, Sequence) and idx < len(references) else None)
        )
        ref_luma = single_ref_luma if single_ref is not None else None
        mask_arr = (
            single_mask
            if single_mask is not None
            else (masks[idx] if isinstance(masks, Sequence) and idx < len(masks) else None)
        )
        prompt_str = (
            single_prompt
            if single_prompt is not None
            else (prompts[idx] if isinstance(prompts, Sequence) and idx < len(prompts) else None)
        )
        item_extra: dict[str, Any] = dict(shared_extra)
        return evaluate_image(
            cand_img,
            policy,
            reference=ref_img,
            mask=mask_arr,
            l2_gate=l2_gate,
            face_identity_gate=face_gate,
            cast_references=cast_references,
            ref_luma=ref_luma,
            prompt=prompt_str,
            registry=reg,
            extra=item_extra,
            vlm_judge=effective_vlm_judge,
            tiers=("L1", "L2"),
        )

    n = len(candidates)
    per_item_gates = _map_workers(_eval_one, range(n), workers)

    # Stage 2: Near-duplicate dedup BEFORE L3 VLM & batch_consistency so duplicates never waste VLM tokens
    # or hijack cohort stats; register only verified L1/L2 PASS images (pruned later if L3/batch rejects).
    deduplicator = BatchDeduplicator(policy.near_duplicate) if policy.near_duplicate.enabled else None
    dedup_start_pos = 0
    if deduplicator is not None and policy.near_duplicate.index_path:
        deduplicator.load_index(policy.near_duplicate.index_path, base_dir=Path.cwd())
        dedup_start_pos = len(deduplicator.store.entries)

    if deduplicator is not None:
        use_dedup_emb = policy.near_duplicate.embedding_verify_threshold is not None and l2_gate is not None
        for idx, (cand_img, gate_results) in enumerate(zip(candidates, per_item_gates)):
            pre_decision = engine.decide(gate_results, policy=policy)
            dedup_emb = l2_gate.embed_image(cand_img) if (use_dedup_emb and l2_gate is not None) else None
            gate_results.append(
                deduplicator.check_and_register(
                    idx,
                    cand_img.path.name,
                    cand_img,
                    accept_if_unique=(pre_decision.status == "PASS"),
                    embedding=dedup_emb,
                )
            )

    # Stage 3: Run L3 plugins (e.g., VLMJudge) AFTER L1/L2 + near_duplicate so rejected duplicates skip VLM (0 API calls)
    has_active_l3 = (
        policy.vlm_judge.enabled
        or effective_vlm_judge is not None
        or any(getattr(p, "fn", None) is not _eval_vlm_judge for p in reg.list_plugins(tier="L3"))
    )
    if has_active_l3:
        def _eval_l3(idx: int) -> list[GateResult]:
            cand_img = candidates[idx]
            ref_img = (
                single_ref
                if single_ref is not None
                else (references[idx] if isinstance(references, Sequence) and idx < len(references) else None)
            )
            mask_arr = (
                single_mask
                if single_mask is not None
                else (masks[idx] if isinstance(masks, Sequence) and idx < len(masks) else None)
            )
            prompt_str = (
                single_prompt
                if single_prompt is not None
                else (prompts[idx] if isinstance(prompts, Sequence) and idx < len(prompts) else None)
            )
            prior_rej = any(r.status == "REJECT" for r in per_item_gates[idx])
            item_extra: dict[str, Any] = {**shared_extra, "prior_hard_reject": prior_rej}
            return evaluate_image(
                cand_img,
                policy,
                reference=ref_img,
                mask=mask_arr,
                l2_gate=l2_gate,
                face_identity_gate=face_gate,
                cast_references=cast_references,
                ref_luma=single_ref_luma if single_ref is not None else None,
                prompt=prompt_str,
                registry=reg,
                extra=item_extra,
                vlm_judge=effective_vlm_judge,
                tiers=("L3",),
            )

        l3_per_item = _map_workers(_eval_l3, range(n), workers)
        for gate_results, l3_res in zip(per_item_gates, l3_per_item):
            gate_results.extend(l3_res)

    # Stage 3: Post-L1/post-dedup batch consistency pass (excluding rejected/duplicate frames)
    if policy.batch_consistency.enabled:
        bc_gate = BatchConsistencyGate(policy.batch_consistency)
        sigs: list[BatchImageSignature] = [
            bc_gate.extract_signature(c, item_id=f"{i}:{c.path.name}") for i, c in enumerate(candidates)
        ]
        valid_mask = [engine.decide(gr, policy=policy).status == "PASS" for gr in per_item_gates]
        ref_sigs_arg: list[BatchImageSignature | None] | BatchImageSignature | None
        if single_ref is not None:
            ref_sigs_arg = bc_gate.extract_signature(single_ref)
        elif isinstance(references, Sequence):
            ref_sigs_arg = [
                bc_gate.extract_signature(ref_item)
                if i < len(references) and (ref_item := references[i]) is not None
                else None
                for i in range(n)
            ]
        else:
            ref_sigs_arg = None
        bc_results = bc_gate.evaluate_cohort(sigs, valid_mask=valid_mask, reference_sigs=ref_sigs_arg)
        for gate_results, bc_res in zip(per_item_gates, bc_results):
            gate_results.append(bc_res)

    records: list[dict[str, Any]] = []
    passed_indices: list[int] = []
    reviewed_indices: list[int] = []
    rejected_indices: list[int] = []

    for idx, (cand_img, gate_results) in enumerate(zip(candidates, per_item_gates)):
        decision = engine.decide(gate_results, policy=policy)
        if decision.status == "PASS":
            passed_indices.append(idx)
        elif decision.status == "REVIEW":
            reviewed_indices.append(idx)
        else:
            rejected_indices.append(idx)

        records.append(_build_eval_record(
            idx, cand_img.path.name, decision, gate_results,
            cand_img.icc_converted, cand_img.icc_status, cand_img.fmt,
            extra={"action": _classify_manifest_action(decision.reason_codes, decision.status)},
        ))

    if deduplicator is not None and policy.near_duplicate.index_path:
        non_pass = set(rejected_indices) | set(reviewed_indices)
        if non_pass:
            deduplicator.prune_recent_indices(non_pass, start_pos=dedup_start_pos)
        deduplicator.save_index(policy.near_duplicate.index_path, base_dir=Path.cwd())

    return BatchEvalResult(
        total=n,
        passed=len(passed_indices),
        rejected=len(rejected_indices),
        passed_indices=passed_indices,
        rejected_indices=rejected_indices,
        results=tuple(records),
        reviewed=len(reviewed_indices),
        reviewed_indices=reviewed_indices,
    )


def run_batch_qa(
    input_path: str | Path,
    output_dir: str | Path,
    policy: PolicyConfig,
    reference_path: str | Path | None = None,
    mask_path: str | Path | None = None,
    route_mode: Literal["copy", "move", "symlink", "none"] = "copy",
    recursive: bool = False,
    *,
    workers: int = 1,
    registry: GateRegistry | None = None,
    prompts: Sequence[str | None] | str | None = None,
    vlm_judge: Any = None,
    cast_references: Mapping[str, str | Path] | None = None,
    face_identity_gate: FaceIdentityGate | None = None,
) -> BatchSummary:
    """Audit a single image or directory of images, routing to pass/, review/, and reject/."""
    if route_mode not in _VALID_ROUTE_MODES:
        raise ValueError(
            f"Invalid route_mode '{route_mode}': expected one of {sorted(_VALID_ROUTE_MODES)}"
        )
    if workers < 1:
        raise ValueError("workers must be >= 1")

    in_p = Path(input_path)
    out_p = Path(output_dir)

    ref_p = Path(reference_path) if reference_path is not None else None
    msk_p = Path(mask_path) if mask_path is not None else None

    _validate_aux_path(ref_p, "Reference")
    _validate_aux_path(msk_p, "Mask")

    l2_gate = _init_l2_gate(policy)
    face_gate = face_identity_gate if face_identity_gate is not None else _init_face_identity_gate(policy)
    effective_vlm_judge = _resolve_vlm_judge(policy, vlm_judge)

    loaded_cast_refs: dict[str, LoadedImage] | None = None
    if cast_references:
        if not policy.face_identity.enabled:
            raise PolicyError(
                "cast_references / --cast was provided, but policy.gates.face_identity.enabled is false. "
                "Use a policy with face_identity enabled (e.g. multi_person_story_qa) or enable it in YAML."
            )
        loaded_cast_refs = {}
        for char_name, raw_cast_path in cast_references.items():
            cp = Path(raw_cast_path)
            _check_no_symlink_in_path(cp)
            _validate_aux_path(cp, f"Cast reference '{char_name}'")
            if not cp.is_file():
                raise FileNotFoundError(f"Cast reference '{char_name}' must be an image file: {cp}")
            loaded_cast_refs[str(char_name)] = load_image_srgb(cp, base_dir=cp.parent, allow_symlinks=False)

    candidates = _collect_inputs(in_p, recursive=recursive, exclude_dir=out_p)
    reg = registry if registry is not None else build_default_registry()
    engine = DecisionEngine()

    cached_single_ref: LoadedImage | None = None
    cached_single_ref_luma: np.ndarray | None = None
    ref_dir_index = None
    if ref_p is not None:
        if ref_p.is_file():
            cached_single_ref = load_image_srgb(ref_p, base_dir=ref_p.parent, allow_symlinks=False)
            cached_single_ref_luma = _rgb_to_luma(cached_single_ref.rgb)
        elif ref_p.is_dir():
            ref_dir_index = _build_dir_index(ref_p, recursive=recursive)

    cached_single_mask: np.ndarray | None = None
    msk_dir_index = None
    if msk_p is not None:
        if msk_p.is_file():
            cached_single_mask = load_alpha_mask(
                msk_p, expected_size=None, semantics=policy.mask_semantics, base_dir=msk_p.parent, allow_symlinks=False
            )
        elif msk_p.is_dir():
            msk_dir_index = _build_dir_index(msk_p, recursive=recursive)

    out_p.mkdir(parents=True, exist_ok=True)
    pass_dir = out_p / "pass"
    review_dir = out_p / "review"
    reject_dir = out_p / "reject"
    if route_mode != "none":
        pass_dir.mkdir(parents=True, exist_ok=True)
        reject_dir.mkdir(parents=True, exist_ok=True)

    bc_gate_disk = BatchConsistencyGate(policy.batch_consistency) if policy.batch_consistency.enabled else None
    disk_shared_extra = _build_shared_gate_extra(policy)
    deduplicator = BatchDeduplicator(policy.near_duplicate) if policy.near_duplicate.enabled else None
    if deduplicator is not None and policy.near_duplicate.index_path:
        idx_p = Path(policy.near_duplicate.index_path)
        idx_target = idx_p if idx_p.is_absolute() else (out_p / idx_p)
        deduplicator.load_index(idx_target, base_dir=out_p)

    has_active_l3_disk = (
        policy.vlm_judge.enabled
        or effective_vlm_judge is not None
        or any(getattr(p, "fn", None) is not _eval_vlm_judge for p in reg.list_plugins(tier="L3"))
    )

    def _process_path(args: tuple[int, Path]) -> dict[str, Any]:
        batch_idx, cand_path = args
        rel_path = cand_path.relative_to(in_p) if in_p.is_dir() else Path(cand_path.name)
        rel_posix = rel_path.as_posix()

        if cand_path.is_symlink():
            return {
                "kind": "symlink",
                "batch_idx": batch_idx,
                "cand_path": cand_path,
                "rel_path": rel_path,
                "rel_posix": rel_posix,
            }

        base_in_dir = in_p if in_p.is_dir() else in_p.parent
        try:
            _check_no_symlink_in_path(cand_path)
            cand_img = load_image_srgb(cand_path, base_dir=base_in_dir, allow_symlinks=False)
        except PathSecurityError as exc:
            return {
                "kind": "symlink",
                "batch_idx": batch_idx,
                "cand_path": cand_path,
                "rel_path": rel_path,
                "rel_posix": rel_posix,
                "err": str(exc),
            }
        except ImageDecodeError as exc:
            return {
                "kind": "decode_err",
                "batch_idx": batch_idx,
                "cand_path": cand_path,
                "rel_path": rel_path,
                "rel_posix": rel_posix,
                "err": str(exc),
            }

        ref_img = cached_single_ref
        ref_luma = cached_single_ref_luma
        ref_decode_err: str | None = None
        paired_ref_path: Path | None = None
        if ref_img is None and ref_p is not None:
            paired_ref = _resolve_paired_file(cand_path, rel_path, ref_p, ref_dir_index)
            if paired_ref is not None:
                paired_ref_path = paired_ref
                try:
                    ref_img = load_image_srgb(paired_ref, base_dir=ref_p, allow_symlinks=False)
                except ImageDecodeError as exc:
                    ref_decode_err = str(exc)

        mask_arr: np.ndarray | None = None
        mask_err_code: str | None = None
        mask_err_msg: str | None = None
        paired_mask_path: Path | None = None
        expected_mask_size = (
            (ref_img.width, ref_img.height) if ref_img is not None else (cand_img.width, cand_img.height)
        )
        if cached_single_mask is not None:
            mh, mw = cached_single_mask.shape[:2]
            if (mw, mh) != expected_mask_size:
                mask_err_code = "SIZE_MISMATCH"
                mask_err_msg = f"Mask size {(mw, mh)} does not match expected image size {expected_mask_size}"
            else:
                mask_arr = cached_single_mask
        elif msk_p is not None:
            paired_mask = _resolve_paired_file(cand_path, rel_path, msk_p, msk_dir_index)
            if paired_mask is not None:
                paired_mask_path = paired_mask
                try:
                    mask_arr = load_alpha_mask(
                        paired_mask,
                        expected_size=expected_mask_size,
                        semantics=policy.mask_semantics,
                        base_dir=msk_p,
                        allow_symlinks=False,
                    )
                except SizeMismatchError as exc:
                    mask_err_code = "SIZE_MISMATCH"
                    mask_err_msg = str(exc)
                except ImageDecodeError as exc:
                    mask_err_code = "MASK_DECODE_ERROR"
                    mask_err_msg = str(exc)

        prompt_str = (
            prompts
            if isinstance(prompts, str)
            else (prompts[batch_idx] if isinstance(prompts, Sequence) and batch_idx < len(prompts) else None)
        )
        item_extra: dict[str, Any] = dict(disk_shared_extra)
        gate_results = evaluate_image(
            cand_img,
            policy,
            reference=ref_img,
            mask=mask_arr,
            l2_gate=l2_gate,
            face_identity_gate=face_gate,
            cast_references=loaded_cast_refs,
            ref_decode_err=ref_decode_err,
            mask_err_code=mask_err_code,
            mask_err_msg=mask_err_msg,
            ref_luma=ref_luma,
            prompt=prompt_str,
            registry=reg,
            extra=item_extra,
            vlm_judge=effective_vlm_judge,
            tiers=("L1", "L2"),
        )
        bc_sig = (
            bc_gate_disk.extract_signature(cand_img, item_id=rel_posix)
            if bc_gate_disk is not None
            else None
        )
        paired_ref_sig = (
            bc_gate_disk.extract_signature(ref_img)
            if (bc_gate_disk is not None and cached_single_ref is None and ref_img is not None)
            else None
        )
        dedup_sig: DedupSignature | None = (
            deduplicator.extract_signature(cand_img) if deduplicator is not None else None
        )
        dedup_emb: np.ndarray | None = (
            l2_gate.embed_image(cand_img)
            if (
                deduplicator is not None
                and policy.near_duplicate.embedding_verify_threshold is not None
                and l2_gate is not None
            )
            else None
        )
        return {
            "kind": "ok",
            "batch_idx": batch_idx,
            "cand_path": cand_path,
            "base_in_dir": base_in_dir,
            "paired_ref_path": paired_ref_path,
            "paired_mask_path": paired_mask_path,
            "rel_path": rel_path,
            "rel_posix": rel_posix,
            "dedup_sig": dedup_sig,
            "dedup_emb": dedup_emb,
            "icc_converted": cand_img.icc_converted,
            "icc_status": cand_img.icc_status,
            "fmt": cand_img.fmt,
            "bc_sig": bc_sig,
            "paired_ref_sig": paired_ref_sig,
            "gate_results": gate_results,
            "prompt_str": prompt_str,
        }

    stage_items = _map_workers(_process_path, list(enumerate(candidates)), workers)

    # Stage 2 (disk): Run near_duplicate dedup BEFORE batch_consistency so duplicates cannot hijack cohort stats,
    # and register only verified PASS frames (never REJECT or REVIEW).
    dedup_start_pos = len(deduplicator.store.entries) if deduplicator is not None else 0
    if deduplicator is not None:
        for it in stage_items:
            if it["kind"] != "ok":
                continue
            dedup_sig_item: DedupSignature | None = it["dedup_sig"]
            if dedup_sig_item is None:
                continue
            gr_item: list[GateResult] = it["gate_results"]
            pre_dec = engine.decide(gr_item, policy=policy)
            gr_item.append(
                deduplicator.check_and_register_signature(
                    it["batch_idx"],
                    it["rel_posix"],
                    dedup_sig_item,
                    accept_if_unique=(pre_dec.status == "PASS"),
                    embedding=it.get("dedup_emb"),
                )
            )

    # Stage 3 (disk): Run L3 plugins AFTER L1/L2 + near_duplicate so duplicates skip paid VLM calls.
    # Reload images on demand per worker so memory stays O(workers) instead of O(N) on large batches.
    if has_active_l3_disk:
        has_custom_l3_disk = any(getattr(p, "fn", None) is not _eval_vlm_judge for p in reg.list_plugins(tier="L3"))
        ok_l3_items = [it for it in stage_items if it["kind"] == "ok"]
        if ok_l3_items:
            def _eval_disk_l3(it: dict[str, Any]) -> list[GateResult]:
                prior_rej = any(r.status == "REJECT" for r in it["gate_results"])
                if (
                    prior_rej
                    and not has_custom_l3_disk
                    and policy.vlm_judge.enabled
                    and policy.vlm_judge.skip_if_l1_rejected
                ):
                    return [
                        GateResult(
                            gate="vlm_judge",
                            status="SKIPPED",
                            reason_code="PRIOR_HARD_GATE_REJECT",
                            message="Skipped VLM judge because prior L1/L2/dedup gate already rejected this image",
                        )
                    ]
                cand_img_l3 = load_image_srgb(it["cand_path"], base_dir=it["base_in_dir"], allow_symlinks=False)
                ref_img_l3 = cached_single_ref
                if ref_img_l3 is None and ref_p is not None and it.get("paired_ref_path") is not None:
                    try:
                        ref_img_l3 = load_image_srgb(it["paired_ref_path"], base_dir=ref_p, allow_symlinks=False)
                    except ImageDecodeError:
                        ref_img_l3 = None
                mask_arr_l3 = cached_single_mask
                if mask_arr_l3 is None and msk_p is not None and it.get("paired_mask_path") is not None:
                    exp_sz = (
                        (ref_img_l3.width, ref_img_l3.height)
                        if ref_img_l3 is not None
                        else (cand_img_l3.width, cand_img_l3.height)
                    )
                    try:
                        mask_arr_l3 = load_alpha_mask(
                            it["paired_mask_path"],
                            expected_size=exp_sz,
                            semantics=policy.mask_semantics,
                            base_dir=msk_p,
                            allow_symlinks=False,
                        )
                    except (SizeMismatchError, ImageDecodeError):
                        mask_arr_l3 = None
                item_extra: dict[str, Any] = {**disk_shared_extra, "prior_hard_reject": prior_rej}
                return evaluate_image(
                    cand_img_l3,
                    policy,
                    reference=ref_img_l3,
                    mask=mask_arr_l3,
                    l2_gate=l2_gate,
                    face_identity_gate=face_gate,
                    cast_references=loaded_cast_refs,
                    prompt=it.get("prompt_str"),
                    registry=reg,
                    extra=item_extra,
                    vlm_judge=effective_vlm_judge,
                    tiers=("L3",),
                )

            l3_disk_results = _map_workers(_eval_disk_l3, ok_l3_items, workers)
            for it, l3_res in zip(ok_l3_items, l3_disk_results):
                it["gate_results"].extend(l3_res)

    if bc_gate_disk is not None:
        ok_items = [it for it in stage_items if it["kind"] == "ok" and it.get("bc_sig") is not None]
        if ok_items:
            ok_sigs = [it["bc_sig"] for it in ok_items]
            ok_valid_mask = [
                engine.decide(it["gate_results"], policy=policy).status == "PASS"
                for it in ok_items
            ]
            disk_ref_sig = bc_gate_disk.extract_signature(cached_single_ref) if cached_single_ref is not None else None
            ref_sigs_disk: list[BatchImageSignature | None] | BatchImageSignature | None = (
                disk_ref_sig if disk_ref_sig is not None else [it.get("paired_ref_sig") for it in ok_items]
            )
            bc_results_disk = bc_gate_disk.evaluate_cohort(
                ok_sigs, valid_mask=ok_valid_mask, reference_sigs=ref_sigs_disk
            )
            for it, bc_res in zip(ok_items, bc_results_disk):
                it["gate_results"].append(bc_res)

    records: list[dict[str, Any]] = []
    passed_indices: list[int] = []
    reviewed_indices: list[int] = []
    rejected_indices: list[int] = []

    manifest_path = out_p / "reroll_manifest.jsonl"
    manifest_lines: list[str] = []

    def _append_manifest(b_idx: int, c_path: Path, r_posix: str, codes: list[str], act: str) -> None:
        manifest_lines.append(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "batch_index": b_idx,
                    "file": c_path.name,
                    "relative_path": r_posix,
                    "source_path": str(c_path),
                    "policy": policy.name,
                    "reason_codes": codes,
                    "action": act,
                },
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )

    for item in stage_items:
        batch_idx = item["batch_idx"]
        cand_path = item["cand_path"]
        rel_path = item["rel_path"]
        rel_posix = item["rel_posix"]
        kind = item["kind"]

        if kind in {"symlink", "decode_err"}:
            is_sym = kind == "symlink"
            g_name = "security" if is_sym else "decode"
            r_code = "SYMLINK_NOT_ALLOWED" if is_sym else "DECODE_ERROR"
            err_res = GateResult(
                gate=g_name, status="REJECT", reason_code=r_code,
                message=(item.get("err") or f"Refusing symlink input: {rel_posix}") if is_sym else item["err"],
            )
            can_route_decode_err = False
            if not is_sym:
                try:
                    st_err = os.lstat(cand_path)
                    can_route_decode_err = (
                        stat.S_ISREG(st_err.st_mode) and st_err.st_size <= DEFAULT_MAX_IMAGE_BYTES
                    )
                except OSError:
                    can_route_decode_err = False
            routed = (
                _route_file(cand_path, reject_dir, (pass_dir, review_dir), route_mode, rel_path)
                if can_route_decode_err
                else None
            )
            rejected_indices.append(batch_idx)
            records.append({
                "batch_index": batch_idx, "file": cand_path.name, "relative_path": rel_posix,
                "source_path": str(cand_path), "status": "REJECT", "reason_codes": [r_code],
                "triggered_rules": [g_name], "quality_score": None, "confidence": None,
                "hard_gate_failed": True,
                "remediation_hints": ["Replace symlink with a regular image file." if is_sym else "Check file integrity or install pillow-heif for HEIC/HEIF."],
                "recommend_reroll": not is_sym,
                "dimensions": {"technical_quality": 0.0, "entity_consistency": None},
                "icc_converted": None, "icc_status": "skipped" if is_sym else "error",
                "format": None, "routed_to": routed, "gates": [err_res.to_dict()],
            })
            _append_manifest(batch_idx, cand_path, rel_posix, [r_code], "fix_input" if is_sym else "reroll")
            continue

        gate_results: list[GateResult] = item["gate_results"]
        decision = engine.decide(gate_results, policy=policy)
        if decision.status == "PASS":
            routed = _route_file(cand_path, pass_dir, (reject_dir, review_dir), route_mode, rel_path)
            passed_indices.append(batch_idx)
        elif decision.status == "REVIEW":
            if route_mode != "none":
                review_dir.mkdir(parents=True, exist_ok=True)
            routed = _route_file(cand_path, review_dir, (pass_dir, reject_dir), route_mode, rel_path)
            reviewed_indices.append(batch_idx)
            _append_manifest(batch_idx, cand_path, rel_posix, list(decision.reason_codes), _classify_manifest_action(decision.reason_codes, decision.status))
        else:
            routed = _route_file(cand_path, reject_dir, (pass_dir, review_dir), route_mode, rel_path)
            rejected_indices.append(batch_idx)
            _append_manifest(
                batch_idx, cand_path, rel_posix, list(decision.reason_codes),
                _classify_manifest_action(decision.reason_codes, decision.status),
            )

        records.append(_build_eval_record(
            batch_idx, cand_path.name, decision, gate_results,
            item["icc_converted"], item["icc_status"], item["fmt"],
            extra={"relative_path": rel_posix, "source_path": str(cand_path), "routed_to": routed},
        ))

    _atomic_write_text(manifest_path, "".join(manifest_lines))

    if deduplicator is not None and policy.near_duplicate.index_path:
        non_pass = set(rejected_indices) | set(reviewed_indices)
        deduplicator.prune_recent_indices(non_pass, start_pos=dedup_start_pos)
        idx_p = Path(policy.near_duplicate.index_path)
        idx_target = idx_p if idx_p.is_absolute() else (out_p / idx_p)
        deduplicator.save_index(idx_target, base_dir=out_p)

    report_path = out_p / "qa_report.json"
    summary_dict: dict[str, Any] = {
        "total": len(candidates),
        "passed": len(passed_indices),
        "reviewed": len(reviewed_indices),
        "rejected": len(rejected_indices),
        "passed_indices": passed_indices,
        "reviewed_indices": reviewed_indices,
        "rejected_indices": rejected_indices,
    }
    vlm_stats = _summarize_vlm_stats(records)
    if vlm_stats is not None:
        summary_dict["vlm_stats"] = vlm_stats
    report_payload = {
        "schema_version": SCHEMA_VERSION,
        "imageseal_version": __version__,
        "policy": policy.name,
        "mask_semantics": policy.mask_semantics,
        "route_mode": route_mode,
        "recursive": recursive,
        "workers": workers,
        "summary": summary_dict,
        "results": records,
    }
    _atomic_write_text(
        report_path, json.dumps(report_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )

    return BatchSummary(
        total=len(candidates),
        passed=len(passed_indices),
        rejected=len(rejected_indices),
        passed_indices=passed_indices,
        rejected_indices=rejected_indices,
        report_path=report_path,
        manifest_path=manifest_path,
        results=tuple(records),
        reviewed=len(reviewed_indices),
        reviewed_indices=reviewed_indices,
    )
