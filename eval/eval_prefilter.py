#!/usr/bin/env python3
"""Labeled pre-filter evaluation scaffold for Imageseal.

Measures real-world pre-filter drop rate (砍掉率) and false-reject rate (误杀率)
against a human-labeled dataset (recommended: 100-200 real generated images).

Usage:
    # 1. Generate a blank CSV template from a folder of real images
    PYTHONPATH=src python3 eval/eval_prefilter.py \\
        --init-template --images-dir ./real_batch --out ./labels.csv

    # 2. Evaluate a labeled CSV/JSONL dataset against a policy
    PYTHONPATH=src python3 eval/eval_prefilter.py \\
        --labels ./labels.csv --images-dir ./real_batch \\
        --policy t2i_batch_hygiene --out ./eval_report

    # 3. Run synthetic end-to-end smoke check (NOT a real accuracy benchmark)
    PYTHONPATH=src python3 eval/eval_prefilter.py --smoke-demo --out /tmp/eval_smoke
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter

from imageseal import ImageDecodeError, PolicyError, evaluate_batch, load_policy, load_preset
from imageseal.io import SUPPORTED_EXTENSIONS, load_image_srgb

MIN_RECOMMENDED_SAMPLES = 100
VALID_HUMAN_LABELS = frozenset({"pass", "reject"})


@dataclass(frozen=True)
class LabeledSample:
    image: str
    path: Path
    human_label: str  # "pass" | "reject"
    reason: str
    notes: str = ""


def _md_cell(val: Any) -> str:
    return str(val).replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").strip()


def _load_policy_arg(policy_arg: str) -> tuple[str, Any]:
    candidate = Path(policy_arg)
    if candidate.is_file():
        return str(candidate), load_policy(candidate)
    return policy_arg, load_preset(policy_arg)


def _strip_index_path(policy: Any) -> Any:
    """Keep evaluation strictly read-only by disabling persistent dedup index writes."""
    if getattr(policy, "near_duplicate", None) is not None and policy.near_duplicate.index_path:
        nd_clean = dataclasses.replace(policy.near_duplicate, index_path=None)
        return dataclasses.replace(policy, near_duplicate=nd_clean)
    return policy


def _init_template(images_dir: Path, out_csv: Path, recursive: bool = False) -> int:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    iterator = images_dir.rglob("*") if recursive else images_dir.iterdir()
    files = sorted(
        p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No supported images found in: {images_dir}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "human_label", "reason", "notes"])
        for p in files:
            rel = p.relative_to(images_dir).as_posix()
            writer.writerow([rel, "", "", ""])
    print(f"Wrote annotation template with {len(files)} images to {out_csv}")
    if len(files) < MIN_RECOMMENDED_SAMPLES:
        print(
            f"NOTE: Found {len(files)} images (< {MIN_RECOMMENDED_SAMPLES}). "
            "Collect 100-200 real images before publishing filter/false-reject numbers.",
            file=sys.stderr,
        )
    return 0


def _read_labels(labels_path: Path, images_dir: Path) -> tuple[list[LabeledSample], list[str]]:
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    raw_rows: list[dict[str, str]] = []
    if labels_path.suffix.lower() == ".jsonl":
        for line_no, line in enumerate(labels_path.read_text(encoding="utf-8-sig").splitlines(), 1):
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            if not isinstance(obj, dict):
                raise ValueError(f"{labels_path}:{line_no}: expected JSON object")
            raw_rows.append({k: "" if v is None else str(v) for k, v in obj.items()})
    else:
        with labels_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "image" not in reader.fieldnames or "human_label" not in reader.fieldnames:
                raise ValueError(
                    f"{labels_path}: CSV must contain at least 'image' and 'human_label' columns"
                )
            for row in reader:
                cleaned = {k: (v or "") for k, v in row.items() if k is not None}
                if not any(v.strip() for v in cleaned.values()):
                    continue
                raw_rows.append(cleaned)

    if not raw_rows:
        raise ValueError(f"{labels_path}: no labeled rows found")

    samples: list[LabeledSample] = []
    warnings: list[str] = []
    seen_paths: set[Path] = set()
    root_resolved = images_dir.resolve()

    for idx, row in enumerate(raw_rows, 1):
        img_rel = row.get("image", "").strip()
        label = row.get("human_label", "").strip().lower()
        reason = row.get("reason", "").strip()
        notes = row.get("notes", "").strip()

        if not img_rel:
            raise ValueError(f"{labels_path}: row {idx} has empty 'image'")

        raw_path = images_dir / img_rel
        if raw_path.is_symlink():
            raise ValueError(f"{labels_path}: row {idx} ('{img_rel}') is a symlink, which is not allowed")
        full_path = raw_path.resolve()
        try:
            full_path.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(
                f"{labels_path}: row {idx} ('{img_rel}') escapes --images-dir"
            ) from exc
        if not full_path.is_file():
            raise FileNotFoundError(
                f"{labels_path}: row {idx} image not found at {full_path}"
            )
        if full_path in seen_paths:
            raise ValueError(f"{labels_path}: duplicate image entry '{img_rel}'")
        seen_paths.add(full_path)

        if label not in VALID_HUMAN_LABELS:
            raise ValueError(
                f"{labels_path}: row {idx} ('{img_rel}') has invalid human_label='{label}'; "
                "expected 'pass' or 'reject'"
            )
        if label == "reject" and not reason:
            warnings.append(f"Row {idx} ('{img_rel}') is labeled 'reject' with empty 'reason'.")
            reason = "unspecified"
        elif label == "pass" and not reason:
            reason = "ok"

        samples.append(
            LabeledSample(
                image=img_rel,
                path=full_path,
                human_label=label,
                reason=reason,
                notes=notes,
            )
        )

    return samples, warnings


def _pct(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(num / den, 6)


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%"



MIN_CALIBRATION_PASS_SAMPLES = 5


def suggest_calibrated_thresholds(
    eval_records: list[dict[str, Any]],
    samples: list[LabeledSample],
    policy: Any,
    *,
    max_false_reject: float = 0.02,
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Suggest relaxed L1 thresholds from human-PASS metric distributions to hold false-reject <= max_false_reject."""
    pass_metrics: dict[str, list[float]] = defaultdict(list)
    pass_count = 0
    for sample, rec in zip(samples, eval_records):
        if sample.human_label != "pass":
            continue
        pass_count += 1
        for g in rec.get("gates", ()):
            gname = g.get("gate")
            m = g.get("metrics") or {}
            if gname == "blur" and isinstance(m.get("laplacian_var"), (int, float)):
                pass_metrics["blur.laplacian_var"].append(float(m["laplacian_var"]))
            elif gname == "clipping":
                if isinstance(m.get("highlight_clip_pct"), (int, float)):
                    pass_metrics["clipping.highlight_pct"].append(float(m["highlight_clip_pct"]))
                if isinstance(m.get("shadow_crush_pct"), (int, float)):
                    pass_metrics["clipping.shadow_pct"].append(float(m["shadow_crush_pct"]))
            elif gname == "flat_frame" and isinstance(m.get("luma_std"), (int, float)):
                pass_metrics["flat_frame.luma_std"].append(float(m["luma_std"]))
            elif gname == "noise":
                ns_val = m.get("patch_noise_sigma", m.get("luma_noise_sigma", m.get("noise_sigma")))
                if isinstance(ns_val, (int, float)):
                    pass_metrics["noise.noise_sigma"].append(float(ns_val))

    if pass_count < MIN_CALIBRATION_PASS_SAMPLES:
        return {}, [
            f"CALIBRATION_SKIPPED: found only {pass_count} human-pass samples "
            f"(minimum {MIN_CALIBRATION_PASS_SAMPLES} required to suggest thresholds)."
        ]

    q_low = max(0.0, min(0.25, float(max_false_reject)))
    q_high = 1.0 - q_low
    suggested: dict[str, dict[str, float]] = {}

    if pass_metrics["blur.laplacian_var"] and policy.blur.enabled:
        val = float(np.quantile(pass_metrics["blur.laplacian_var"], q_low)) * 0.90
        suggested["blur"] = {"min_laplacian_var": round(max(1.0, min(policy.blur.min_laplacian_var, val)), 2)}
    if (pass_metrics["clipping.highlight_pct"] or pass_metrics["clipping.shadow_pct"]) and policy.clipping.enabled:
        clip_s: dict[str, float] = {}
        if pass_metrics["clipping.highlight_pct"]:
            hi = float(np.quantile(pass_metrics["clipping.highlight_pct"], q_high)) + 2.0
            clip_s["max_highlight_pct"] = round(min(100.0, max(policy.clipping.max_highlight_pct, hi)), 2)
        if pass_metrics["clipping.shadow_pct"]:
            sh = float(np.quantile(pass_metrics["clipping.shadow_pct"], q_high)) + 2.0
            clip_s["max_shadow_pct"] = round(min(100.0, max(policy.clipping.max_shadow_pct, sh)), 2)
        suggested["clipping"] = clip_s
    if pass_metrics["flat_frame.luma_std"] and policy.flat_frame.enabled:
        ls = float(np.quantile(pass_metrics["flat_frame.luma_std"], q_low)) * 0.90
        suggested["flat_frame"] = {"min_luma_std": round(max(1.0, min(policy.flat_frame.min_luma_std, ls)), 2)}
    if pass_metrics["noise.noise_sigma"] and policy.noise.enabled:
        ns = float(np.quantile(pass_metrics["noise.noise_sigma"], q_high)) * 1.10
        suggested["noise"] = {"max_noise_sigma": round(max(policy.noise.max_noise_sigma, ns), 2)}

    return suggested, []


def _normalize_yaml_value(val: Any) -> Any:
    if isinstance(val, tuple):
        return [_normalize_yaml_value(v) for v in val]
    if isinstance(val, list):
        return [_normalize_yaml_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _normalize_yaml_value(v) for k, v in val.items()}
    return val


def _emit_calibrated_yaml(base_policy: Any, suggested: dict[str, dict[str, float]], out_yaml: Path) -> None:
    """Write a Policy Schema 2.0 YAML preserving all base_policy gates & rules with calibrated overrides."""
    non_gate_fields = {"name", "version", "description", "mask_semantics", "review_rules", "hard_gate_rules"}
    gates_dict: dict[str, Any] = {}
    for fld in dataclasses.fields(base_policy):
        gname = fld.name
        if gname in non_gate_fields:
            continue
        cfg_obj = getattr(base_policy, gname, None)
        if cfg_obj is None or not dataclasses.is_dataclass(cfg_obj):
            continue
        gd = _normalize_yaml_value(dataclasses.asdict(cfg_obj))
        if gname == "near_duplicate":
            gd["index_path"] = None
        if gname in suggested:
            gd.update(suggested[gname])
        gates_dict[gname] = gd
    doc: dict[str, Any] = {
        "name": f"{base_policy.name}_calibrated",
        "version": "2.0",
        "description": f"Calibrated from {base_policy.name} via eval_prefilter.py --suggest-thresholds",
        "mask_semantics": base_policy.mask_semantics,
        "gates": gates_dict,
    }
    if getattr(base_policy, "review_rules", None):
        doc["review_rules"] = dict(base_policy.review_rules)
    if getattr(base_policy, "hard_gate_rules", None):
        doc["hard_gate_rules"] = dict(base_policy.hard_gate_rules)
    out_yaml.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")


def evaluate_labeled_dataset(
    labels_path: Path,
    images_dir: Path,
    policy_arg: str,
    out_dir: Path,
    synthetic_smoke: bool = False,
    *,
    suggest_thresholds: bool = False,
    max_false_reject: float = 0.02,
) -> dict[str, Any]:
    samples, warnings = _read_labels(labels_path, images_dir)
    policy_name, policy = _load_policy_arg(policy_arg)
    policy = _strip_index_path(policy)

    if len(samples) < MIN_RECOMMENDED_SAMPLES:
        warnings.append(
            f"SAMPLE_SIZE_WARNING: n={len(samples)} < {MIN_RECOMMENDED_SAMPLES}. "
            "Do not publish headline filter-rate or false-reject claims until evaluated on 100-200 real labeled images."
        )

    # Decode each image individually so a corrupt file scores as REJECT (DECODE_ERROR) instead of crashing.
    valid_indices: list[int] = []
    valid_loaded: list[Any] = []
    decode_errors: dict[int, str] = {}
    for idx, sample in enumerate(samples):
        try:
            valid_loaded.append(load_image_srgb(sample.path))
            valid_indices.append(idx)
        except (ImageDecodeError, OSError, ValueError) as exc:
            decode_errors[idx] = str(exc)

    eval_by_idx: dict[int, dict[str, Any]] = {}
    if valid_loaded:
        batch_res = evaluate_batch(valid_loaded, policy)
        for idx, item in zip(valid_indices, batch_res.results):
            eval_by_idx[idx] = item

    confusion: dict[str, dict[str, int]] = {
        "pass": {"PASS": 0, "REVIEW": 0, "REJECT": 0},
        "reject": {"PASS": 0, "REVIEW": 0, "REJECT": 0},
    }
    by_reason: dict[str, Counter[str]] = defaultdict(Counter)
    false_rejects: list[dict[str, Any]] = []
    false_reviews: list[dict[str, Any]] = []
    per_image: list[dict[str, Any]] = []

    for idx, sample in enumerate(samples):
        if idx in decode_errors:
            pred = "REJECT"
            codes = ["DECODE_ERROR"]
        else:
            item = eval_by_idx[idx]
            pred = str(item.get("status", "REJECT")).upper()
            codes = list(item.get("reason_codes", []))

        confusion[sample.human_label][pred] = confusion[sample.human_label].get(pred, 0) + 1
        if sample.human_label == "reject":
            by_reason[sample.reason][pred] += 1

        record = {
            "image": sample.image,
            "human_label": sample.human_label,
            "human_reason": sample.reason,
            "imageseal_status": pred,
            "imageseal_reason_codes": codes,
            "notes": sample.notes,
        }
        per_image.append(record)
        if sample.human_label == "pass" and pred == "REJECT":
            false_rejects.append(record)
        elif sample.human_label == "pass" and pred == "REVIEW":
            false_reviews.append(record)

    total = len(samples)
    human_pass = sum(confusion["pass"].values())
    human_reject = sum(confusion["reject"].values())
    pred_reject = confusion["pass"]["REJECT"] + confusion["reject"]["REJECT"]
    pred_review = confusion["pass"]["REVIEW"] + confusion["reject"]["REVIEW"]
    pred_pass = confusion["pass"]["PASS"] + confusion["reject"]["PASS"]

    if human_pass == 0 or human_reject == 0:
        warnings.append(
            "CLASS_IMBALANCE_WARNING: dataset contains only one human label class; "
            "both 'pass' and 'reject' samples are required for a publishable benchmark."
        )

    metrics = {
        "total": total,
        "human_pass": human_pass,
        "human_reject": human_reject,
        "imageseal_pass": pred_pass,
        "imageseal_review": pred_review,
        "imageseal_reject": pred_reject,
        "strict_drop_rate_reject_only": _pct(pred_reject, total),
        "routed_out_rate_reject_plus_review": _pct(pred_reject + pred_review, total),
        "false_reject_rate": _pct(confusion["pass"]["REJECT"], human_pass),
        "false_review_rate": _pct(confusion["pass"]["REVIEW"], human_pass),
        "bad_image_catch_recall_reject_only": _pct(confusion["reject"]["REJECT"], human_reject),
        "bad_image_catch_recall_reject_or_review": _pct(
            confusion["reject"]["REJECT"] + confusion["reject"]["REVIEW"], human_reject
        ),
        "reject_precision": _pct(confusion["reject"]["REJECT"], pred_reject),
    }

    reason_breakdown = {
        reason: {
            "total": sum(cnt.values()),
            "REJECT": cnt["REJECT"],
            "REVIEW": cnt["REVIEW"],
            "PASS": cnt["PASS"],
            "catch_rate_reject_only": _pct(cnt["REJECT"], sum(cnt.values())),
        }
        for reason, cnt in sorted(by_reason.items())
    }

    publishable = (
        (not synthetic_smoke)
        and total >= MIN_RECOMMENDED_SAMPLES
        and human_pass > 0
        and human_reject > 0
    )

    report: dict[str, Any] = {
        "mode": "SYNTHETIC_SMOKE_ONLY" if synthetic_smoke else "LABELED_EVAL",
        "publishable_benchmark": publishable,
        "policy": policy_name,
        "labels_file": "<synthetic-smoke>" if synthetic_smoke else str(labels_path),
        "warnings": warnings,
        "metrics": metrics,
        "confusion_matrix": confusion,
        "by_human_reject_reason": reason_breakdown,
        "false_rejects": false_rejects,
        "false_reviews": false_reviews,
        "per_image": per_image,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    if suggest_thresholds:
        if not (0.0 <= max_false_reject <= 0.25):
            raise ValueError("--max-false-reject must be between 0.0 and 0.25")
        eval_recs_aligned = [eval_by_idx.get(i, {}) for i in range(len(samples))]
        suggested, cal_warns = suggest_calibrated_thresholds(
            eval_recs_aligned, samples, policy, max_false_reject=max_false_reject
        )
        warnings.extend(cal_warns)
        if suggested:
            cal_path = out_dir / "calibrated_policy.yaml"
            _emit_calibrated_yaml(policy, suggested, cal_path)
            report["calibrated_thresholds"] = suggested
            report["calibrated_policy_path"] = str(cal_path)
    json_path = out_dir / "prefilter_eval_report.json"
    md_path = out_dir / "prefilter_eval_report.md"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    m = report["metrics"]
    c = report["confusion_matrix"]
    lines: list[str] = [
        "# Imageseal Pre-Filter Evaluation Report",
        "",
        f"- **Mode**: `{report['mode']}`",
        f"- **Policy**: `{_md_cell(report['policy'])}`",
        f"- **Publishable Benchmark (>= {MIN_RECOMMENDED_SAMPLES} real labeled images, both classes)**: `{report['publishable_benchmark']}`",
        f"- **Total Labeled Images**: `{m['total']}` (Human PASS: `{m['human_pass']}`, Human REJECT: `{m['human_reject']}`)",
        "",
    ]

    if report["warnings"]:
        lines.append("## Warnings")
        lines.append("")
        for w in report["warnings"]:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend(
        [
            "## Headline Pre-Filter Metrics",
            "",
            "| Metric | Value | Count |",
            "| :--- | :--- | :--- |",
            f"| 砍掉率 (Strict Drop Rate: `REJECT` only) | {_fmt_pct(m['strict_drop_rate_reject_only'])} | {m['imageseal_reject']} / {m['total']} |",
            f"| 拦截率 (Routed Out: `REJECT + REVIEW`) | {_fmt_pct(m['routed_out_rate_reject_plus_review'])} | {m['imageseal_reject'] + m['imageseal_review']} / {m['total']} |",
            f"| 误杀率 (False-Reject Rate on Human PASS) | {_fmt_pct(m['false_reject_rate'])} | {c['pass']['REJECT']} / {m['human_pass']} |",
            f"| 误进复核率 (False-Review Rate on Human PASS) | {_fmt_pct(m['false_review_rate'])} | {c['pass']['REVIEW']} / {m['human_pass']} |",
            f"| 废图召回率 (Bad-Image Catch Recall: `REJECT`) | {_fmt_pct(m['bad_image_catch_recall_reject_only'])} | {c['reject']['REJECT']} / {m['human_reject']} |",
            f"| 拒图精确率 (Reject Precision) | {_fmt_pct(m['reject_precision'])} | {c['reject']['REJECT']} / {m['imageseal_reject']} |",
            "",
            "## Confusion Matrix",
            "",
            "| Human Label \\ Imageseal | PASS | REVIEW | REJECT |",
            "| :--- | ---: | ---: | ---: |",
            f"| **human: pass** | {c['pass']['PASS']} | {c['pass']['REVIEW']} | {c['pass']['REJECT']} |",
            f"| **human: reject** | {c['reject']['PASS']} | {c['reject']['REVIEW']} | {c['reject']['REJECT']} |",
            "",
        ]
    )

    if report["by_human_reject_reason"]:
        lines.extend(
            [
                "## Breakdown by Human Reject Reason",
                "",
                "| Human Reason | Total | REJECT | REVIEW | PASS | Catch Rate (`REJECT`) |",
                "| :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for reason, stats in report["by_human_reject_reason"].items():
            lines.append(
                f"| `{_md_cell(reason)}` | {stats['total']} | {stats['REJECT']} | {stats['REVIEW']} | "
                f"{stats['PASS']} | {_fmt_pct(stats['catch_rate_reject_only'])} |"
            )
        lines.append("")

    if report["false_rejects"]:
        lines.extend(
            [
                "## False Rejects (Human PASS -> Imageseal REJECT)",
                "",
                "| Image | Imageseal Reason Codes | Notes |",
                "| :--- | :--- | :--- |",
            ]
        )
        for item in report["false_rejects"]:
            codes = ", ".join(item["imageseal_reason_codes"]) or "-"
            lines.append(
                f"| `{_md_cell(item['image'])}` | `{_md_cell(codes)}` | {_md_cell(item['notes'])} |"
            )
        lines.append("")

    return "\n".join(lines)


def _make_crisp_scene(variant: int, size: int = 512) -> Image.Image:
    """Create structurally distinct, clean synthetic scenes (low noise, high sharpness, no grid gutters)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    if variant == 1:
        # Smooth sunset sky + crisp geometric architecture silhouettes
        r = (210 - 95 * (yy / size) + 20 * (xx / size)).clip(30, 225)
        g = (135 - 50 * (yy / size) + 30 * (xx / size)).clip(30, 225)
        b = (95 + 85 * (yy / size)).clip(30, 225)
        img = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)
        draw.polygon([(40, 440), (170, 120), (310, 440)], fill=(48, 76, 118), outline=(228, 220, 195), width=4)
        draw.ellipse((280, 90, 430, 240), fill=(215, 168, 72), outline=(62, 46, 38), width=4)
        draw.polygon([(240, 440), (370, 210), (475, 440)], fill=(72, 112, 92), outline=(225, 228, 220), width=4)
        for k in range(5):
            y0 = 260 + k * 28
            draw.line((110, y0, 240, y0 - 25), fill=(228, 224, 210), width=3)
        return img
    if variant == 2:
        # Diagonal ocean gradient + crisp curved arcs and discs (distinct dHash from variant 1)
        r = (65 + 115 * (xx / size)).clip(30, 225)
        g = (175 - 70 * (xx / size) + 25 * (yy / size)).clip(30, 225)
        b = (215 - 95 * (yy / size)).clip(30, 225)
        img = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)
        for rad in (190, 145, 100, 55):
            draw.ellipse(
                (170 - rad, 210 - rad, 170 + rad, 210 + rad),
                outline=(226, 224, 218) if rad % 2 == 0 else (44, 58, 78),
                width=5,
            )
        draw.polygon([(310, 95), (465, 165), (395, 385), (275, 300)], fill=(195, 92, 68), outline=(230, 228, 215), width=4)
        draw.line((50, 450, 460, 70), fill=(230, 225, 190), width=4)
        return img
    # Variant 3: Warm studio backdrop + crisp polygonal prism (distinct dHash from variants 1 & 2)
    r = (90 + 110 * (yy / size)).clip(30, 225)
    g = (85 + 95 * (1.0 - xx / size)).clip(30, 225)
    b = (165 - 75 * (yy / size) + 35 * (xx / size)).clip(30, 225)
    img = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.polygon([(95, 90), (420, 115), (360, 310), (130, 270)], fill=(212, 185, 128), outline=(45, 48, 62), width=4)
    draw.ellipse((155, 250, 355, 450), fill=(62, 128, 148), outline=(228, 224, 212), width=5)
    for k in range(6):
        x0 = 130 + k * 42
        draw.line((x0, 110, x0 + 35, 255), fill=(52, 64, 82), width=3)
    return img


def _run_smoke_demo(out_dir: Path, policy_arg: str) -> int:
    with tempfile.TemporaryDirectory(prefix="imageseal_eval_smoke_") as tmp:
        tmp_path = Path(tmp)
        img_dir = tmp_path / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        # 2 crisp pass images (distinct scenes)
        _make_crisp_scene(1).save(img_dir / "01_clean_a.png")
        _make_crisp_scene(2).save(img_dir / "02_clean_b.png")
        # 3 obvious physical rejects (flat frame, heavy blur, blown-out white clipping)
        Image.new("RGB", (512, 512), (128, 128, 128)).save(img_dir / "03_flat_frame.png")
        _make_crisp_scene(1).filter(ImageFilter.GaussianBlur(radius=14)).save(img_dir / "04_heavy_blur.png")
        Image.new("RGB", (512, 512), (255, 255, 255)).save(img_dir / "05_blown_white.png")
        # 1 crisp image tagged as semantic defect (expected to pass L1 and go to downstream VLM)
        _make_crisp_scene(3).save(img_dir / "06_semantic_extra_fingers_placeholder.png")

        labels_csv = tmp_path / "smoke_labels.csv"
        rows = [
            ["01_clean_a.png", "pass", "", "synthetic crisp scene A"],
            ["02_clean_b.png", "pass", "", "synthetic crisp scene B"],
            ["03_flat_frame.png", "reject", "flat_frame", "synthetic flat gray frame"],
            ["04_heavy_blur.png", "reject", "blur", "synthetic gaussian blur"],
            ["05_blown_white.png", "reject", "clipping", "synthetic blown-out white"],
            [
                "06_semantic_extra_fingers_placeholder.png",
                "reject",
                "extra_fingers",
                "synthetic semantic-defect placeholder (expected to pass L1 -> VLM)",
            ],
        ]
        with labels_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "human_label", "reason", "notes"])
            writer.writerows(rows)

        report = evaluate_labeled_dataset(
            labels_path=labels_csv,
            images_dir=img_dir,
            policy_arg=policy_arg,
            out_dir=out_dir,
            synthetic_smoke=True,
        )

    m = report["metrics"]
    print(
        f"[SYNTHETIC_SMOKE_ONLY] total={m['total']} | "
        f"strict_drop={_fmt_pct(m['strict_drop_rate_reject_only'])} | "
        f"false_reject={_fmt_pct(m['false_reject_rate'])} | "
        f"report={out_dir / 'prefilter_eval_report.md'}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Imageseal pre-filter drop rate and false-reject rate on labeled images."
    )
    parser.add_argument("--init-template", action="store_true", help="Create blank labels.csv from --images-dir.")
    parser.add_argument("--smoke-demo", action="store_true", help="Run synthetic 6-image end-to-end smoke check.")
    parser.add_argument("--labels", type=Path, help="Path to human labels CSV or JSONL.")
    parser.add_argument("--images-dir", type=Path, help="Directory containing the labeled images.")
    parser.add_argument("--recursive", action="store_true", help="Scan --images-dir recursively with --init-template.")
    parser.add_argument(
        "--policy",
        default="t2i_batch_hygiene",
        help="Built-in preset name or path to policy YAML (default: t2i_batch_hygiene).",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output CSV path (--init-template) or report directory.")
    parser.add_argument(
        "--suggest-thresholds",
        action="store_true",
        help="Emit calibrated_policy.yaml tuned to human-PASS distributions (requires >=5 pass samples).",
    )
    parser.add_argument(
        "--max-false-reject",
        type=float,
        default=0.02,
        help="Target maximum false-reject quantile for --suggest-thresholds (default: 0.02, range 0.0..0.25).",
    )
    args = parser.parse_args(argv)

    try:
        if args.init_template:
            if not args.images_dir:
                parser.error("--init-template requires --images-dir")
            return _init_template(args.images_dir, args.out, recursive=args.recursive)

        if args.smoke_demo:
            return _run_smoke_demo(args.out, args.policy)

        if not args.labels or not args.images_dir:
            parser.error("Provide --labels and --images-dir (or use --init-template / --smoke-demo)")

        report = evaluate_labeled_dataset(
            labels_path=args.labels,
            images_dir=args.images_dir,
            policy_arg=args.policy,
            out_dir=args.out,
            synthetic_smoke=False,
            suggest_thresholds=args.suggest_thresholds,
            max_false_reject=args.max_false_reject,
        )
    except (FileNotFoundError, ValueError, PolicyError, ImageDecodeError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    m = report["metrics"]
    for w in report["warnings"]:
        print(f"WARNING: {w}", file=sys.stderr)
    print(
        f"Evaluated {m['total']} labeled images with policy '{report['policy']}': "
        f"strict_drop={_fmt_pct(m['strict_drop_rate_reject_only'])} "
        f"({m['imageseal_reject']}/{m['total']}), "
        f"false_reject={_fmt_pct(m['false_reject_rate'])} "
        f"({report['confusion_matrix']['pass']['REJECT']}/{m['human_pass']}). "
        f"Reports written to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
