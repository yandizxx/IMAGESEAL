#!/usr/bin/env python3
"""Opt-in L3 Live VLM Semantic Benchmark Harness for Imageseal.

Measures real-world VLM precision, recall, F1, per-defect catch rate (e.g. hands,
floating, lighting, garbled_text), token spend, and latency on a labeled dataset.
Enforces --max-vlm-calls (default: 50) and fails closed if API key env is unset.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from eval_prefilter import _fmt_pct, _load_policy_arg, _pct, _read_labels, _strip_index_path

from imageseal import ImageDecodeError, PolicyError, VLMJudge, evaluate_batch
from imageseal.io import load_image_srgb

_GUARDRAIL_CODES = frozenset({"VLM_BUDGET_EXCEEDED", "VLM_CIRCUIT_OPEN"})
_API_ERROR_CODES = frozenset({"VLM_API_ERROR", "JUDGE_UNAVAILABLE", "PLUGIN_ERROR"})


def _f1(prec: float | None, rec: float | None) -> float | None:
    if prec is None or rec is None or (prec + rec) == 0.0:
        return None
    return 2.0 * prec * rec / (prec + rec)


def evaluate_vlm_dataset(
    *,
    labels_path: Path,
    images_dir: Path,
    policy: Any,
    out_dir: Path,
    judge: VLMJudge | None = None,
    max_vlm_calls: int = 50,
    workers: int = 1,
    prompt: str | None = None,
) -> dict[str, Any]:
    if max_vlm_calls < 1:
        raise ValueError("--max-vlm-calls must be >= 1")
    samples, warnings = _read_labels(labels_path, images_dir)
    pol = _strip_index_path(policy)
    pol = dataclasses.replace(
        pol,
        vlm_judge=dataclasses.replace(pol.vlm_judge, enabled=True, max_vlm_calls=max_vlm_calls),
    )
    eff_judge = judge if judge is not None else VLMJudge(pol.vlm_judge)

    loaded = []
    valid_indices = []
    for idx, s in enumerate(samples):
        try:
            loaded.append(load_image_srgb(s.path))
            valid_indices.append(idx)
        except (ImageDecodeError, OSError, ValueError) as exc:
            warnings.append(f"Decode error for {s.image}: {exc}")

    eval_by_idx: dict[int, dict[str, Any]] = {}
    if loaded:
        batch_res = evaluate_batch(loaded, pol, prompts=prompt, workers=workers, vlm_judge=eff_judge)
        for idx, rec in zip(valid_indices, batch_res.results):
            eval_by_idx[idx] = rec

    tp = fp = fn = tn = 0
    calls = skipped_prefilter = blocked_guardrail = api_errors = total_tokens = 0
    latencies: list[float] = []
    by_reason: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "caught": 0, "missed": 0, "blocked_by_guardrail": 0, "api_errors": 0}
    )

    for idx, sample in enumerate(samples):
        rec = eval_by_idx.get(idx)
        if rec is None:
            continue
        status = str(rec.get("status", "REJECT")).upper()
        codes = set(rec.get("reason_codes", ()))
        is_blocked = bool(codes & _GUARDRAIL_CODES)
        is_api_error = bool(codes & _API_ERROR_CODES)

        for g in rec.get("gates", ()):
            if g.get("gate") != "vlm_judge":
                continue
            gst = g.get("status")
            grc = g.get("reason_code")
            gm = g.get("metrics") or {}
            if gst == "SKIPPED" and grc == "PRIOR_HARD_GATE_REJECT":
                skipped_prefilter += 1
            elif grc in _GUARDRAIL_CODES:
                blocked_guardrail += 1
            elif gst != "SKIPPED" and grc != "JUDGE_UNAVAILABLE":
                calls += 1
                if isinstance(gm.get("latency_ms"), (int, float)):
                    latencies.append(float(gm["latency_ms"]))
                usage = gm.get("token_usage")
                if isinstance(usage, dict) and isinstance(usage.get("total_tokens"), int):
                    total_tokens += int(usage["total_tokens"])

        if is_api_error:
            api_errors += 1
        if sample.human_label == "reject":
            rsn = sample.reason or "unspecified"
            by_reason[rsn]["total"] += 1
            if is_blocked:
                by_reason[rsn]["blocked_by_guardrail"] += 1
                continue
            if is_api_error:
                by_reason[rsn]["api_errors"] += 1
                continue
            if status in {"REJECT", "REVIEW"}:
                tp += 1
                by_reason[rsn]["caught"] += 1
            else:
                fn += 1
                by_reason[rsn]["missed"] += 1
        else:
            if is_blocked or is_api_error:
                continue
            if status in {"REJECT", "REVIEW"}:
                fp += 1
            else:
                tn += 1

    precision = _pct(tp, tp + fp)
    recall = _pct(tp, tp + fn)
    report: dict[str, Any] = {
        "policy": pol.name,
        "provider": pol.vlm_judge.provider,
        "model": pol.vlm_judge.model or ("gemini-2.5-flash" if pol.vlm_judge.provider == "gemini" else "gpt-4o-mini"),
        "warnings": warnings,
        "metrics": {
            "evaluated_total": tp + fp + fn + tn,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 1) if latencies else None,
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
        },
        "vlm_stats": {
            "calls": calls,
            "skipped_by_prefilter": skipped_prefilter,
            "blocked_by_guardrail": blocked_guardrail,
            "api_errors": api_errors,
            "total_tokens": total_tokens,
        },
        "by_reason": dict(sorted(by_reason.items())),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vlm_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_lines = [
        "# Imageseal Live VLM Semantic Evaluation Report",
        "",
        f"- **Policy**: `{report['policy']}` | **Provider**: `{report['provider']}` (`{report['model']}`)",
        f"- **Precision**: {_fmt_pct(precision)} | **Recall**: {_fmt_pct(recall)} | **F1**: {_fmt_pct(report['metrics']['f1'])}",
        f"- **VLM Calls**: `{calls}` | **Pre-filter Skipped**: `{skipped_prefilter}` | **Guardrail Blocked**: `{blocked_guardrail}` | **API Errors (Excluded)**: `{api_errors}` | **Total Tokens**: `{total_tokens}`",
        "",
        "> **Metric scope**: Precision, recall, and F1 measure end-to-end pipeline decisions (L1 + L2 + L3 VLM) where `REJECT` or `REVIEW` counts as a positive catch; API errors and guardrail blocks are excluded from the denominator.",
        "",
        "| Defect Reason | Total | Caught | Missed | Guardrail Blocked | API Errors |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rsn, st in report["by_reason"].items():
        md_lines.append(
            f"| `{rsn}` | {st['total']} | {st['caught']} | {st['missed']} | {st['blocked_by_guardrail']} | {st['api_errors']} |"
        )
    (out_dir / "vlm_eval_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Opt-in L3 live VLM semantic benchmark harness for Imageseal.")
    parser.add_argument("--labels", type=Path, required=True, help="Path to labeled CSV/JSONL.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory containing labeled images.")
    parser.add_argument("--policy", default="story_physics_vlm", help="Policy preset or YAML (default: story_physics_vlm).")
    parser.add_argument("--provider", choices=["gemini", "openai_compat"], required=True, help="VLM API provider.")
    parser.add_argument("--model", default="", help="Optional model override.")
    parser.add_argument("--base-url", default="", help="Optional VLM API base URL override.")
    parser.add_argument("--check-mode", choices=["text_logic", "physical_logic", "text_and_physics", "custom"], default="", help="Optional VLM check mode override.")
    parser.add_argument("--physics-profile", choices=["photorealistic", "product", "stylized"], default="", help="Optional physics profile override.")
    parser.add_argument("--prompt", default="", help="Optional scene context prompt passed to VLM judge.")
    parser.add_argument("--api-key-env", default="", help="API key env var name (default: GEMINI_API_KEY / OPENAI_API_KEY).")
    parser.add_argument("--max-vlm-calls", type=int, default=50, help="Hard call budget cap (default: 50).")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent workers (default: 1).")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for vlm_eval_report.md/.json.")
    args = parser.parse_args(argv)

    env_name = args.api_key_env.strip() or ("GEMINI_API_KEY" if args.provider == "gemini" else "OPENAI_API_KEY")
    if not os.environ.get(env_name, "").strip():
        print(f"ERROR: VLM API key environment variable '{env_name}' is not set (fail-closed, 0 HTTP calls made).", file=sys.stderr)
        return 1

    try:
        from imageseal.gates_vlm import validate_vlm_base_url
        from imageseal.policy import _check_vlm_judge

        _pname, pol = _load_policy_arg(args.policy)
        vlm_cfg = dataclasses.replace(
            pol.vlm_judge,
            enabled=True,
            provider=args.provider,
            model=args.model or pol.vlm_judge.model,
            base_url=validate_vlm_base_url(args.base_url) if args.base_url else pol.vlm_judge.base_url,
            check_mode=args.check_mode or pol.vlm_judge.check_mode,
            physics_profile=args.physics_profile or pol.vlm_judge.physics_profile,
            api_key_env=env_name,
            max_vlm_calls=args.max_vlm_calls,
        )
        _check_vlm_judge(vlm_cfg)
        pol = dataclasses.replace(pol, vlm_judge=vlm_cfg)
        rep = evaluate_vlm_dataset(
            labels_path=args.labels,
            images_dir=args.images_dir,
            policy=pol,
            out_dir=args.out,
            max_vlm_calls=args.max_vlm_calls,
            workers=args.workers,
            prompt=args.prompt or None,
        )
    except (FileNotFoundError, ValueError, PolicyError, ImageDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    m = rep["metrics"]
    vs = rep["vlm_stats"]
    print(
        f"Evaluated {m['evaluated_total']} images via {rep['provider']} ({rep['model']}): "
        f"P={_fmt_pct(m['precision'])}, R={_fmt_pct(m['recall'])}, F1={_fmt_pct(m['f1'])}, "
        f"calls={vs['calls']}, tokens={vs['total_tokens']}. Reports written to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
