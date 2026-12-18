# Labeled Pre-Filter Evaluation Scaffold (`eval/`)

Use this scaffold to measure Imageseal's real-world **砍掉率 (Strict Drop Rate)** and **误杀率 (False-Reject Rate)** on **100–200 real generated images** from your own pipeline before quoting any savings or tuning thresholds.

> **Discipline Rule**: Do not publish or claim filter-rate or false-reject numbers until you have run `eval_prefilter.py` on at least 100–200 real human-labeled images (containing both `pass` and `reject` samples) from your actual workload.

## 1. Annotation Format (`labels.csv` or `labels.jsonl`)

Each row corresponds to one image inside `--images-dir` (Excel UTF-8 BOM CSVs and trailing blank lines are handled safely; symlinks and paths escaping `--images-dir` are rejected):

| Column | Required | Allowed Values / Format |
| :--- | :--- | :--- |
| `image` | Yes | Relative path under `--images-dir` (e.g. `img_0001.png` or `batch_a/01.jpg`). |
| `human_label` | Yes | `pass` or `reject` (case-insensitive). |
| `reason` | Recommended when `reject` | Short defect tag, e.g. `blur`, `clipping`, `noise`, `border_collage`, `duplicate`, `extra_fingers`, `garbled_text`, `face_distortion`, `prompt_mismatch`. Missing reject reasons default to `unspecified` with a warning; leave empty or `ok` for `pass`. |
| `notes` | Optional | Free-text reviewer note. |

See [`labels_template.csv`](labels_template.csv) for the exact header and example rows.

## 2. Three-Step Workflow

> **Preset Scope**: `eval_prefilter.py` evaluates zero-reference, zero-mask policies (such as `t2i_batch_hygiene`, `creative_art`, `brand_consistency`, `social_media_content`, or custom YAML). It strips `near_duplicate.index_path` in memory so evaluation stays strictly read-only.

```bash
# Step 1: Auto-generate a blank labels.csv for your 100-200 real images
# (add --recursive if your images live in nested subfolders)
PYTHONPATH=src python3 eval/eval_prefilter.py \
  --init-template --images-dir ./real_batch --out ./labels.csv

# Step 2: Manually label human_label (pass|reject) and reason in a spreadsheet or editor

# Step 3: Run pre-filter evaluation and generate Markdown + JSON reports
PYTHONPATH=src python3 eval/eval_prefilter.py \
  --labels ./labels.csv \
  --images-dir ./real_batch \
  --policy t2i_batch_hygiene \
  --out ./eval_report
```

Outputs written to `--out`:
- `prefilter_eval_report.md`: Human-readable summary (confusion matrix, headline metrics, per-reason breakdown, and exact list of false-rejected images with Imageseal reason codes).
- `prefilter_eval_report.json`: Machine-readable report for CI tracking or threshold sweeps.

## 3. Metric Definitions

- **砍掉率 (Strict Drop Rate: `REJECT` only)**:
  `imageseal_reject / total` — fraction of all images dropped before reaching the VLM if only `REJECT` is skipped.
- **拦截率 (Routed Out: `REJECT + REVIEW`)**:
  `(imageseal_reject + imageseal_review) / total` — fraction held back from VLM if `REVIEW` goes to a human queue instead of the VLM.
- **误杀率 (False-Reject Rate on Human PASS)**:
  `count(human == pass AND imageseal == REJECT) / count(human == pass)` — share of good images wrongly dropped by the pre-filter (the primary metric to keep near zero).
- **误进复核率 (False-Review Rate on Human PASS)**:
  `count(human == pass AND imageseal == REVIEW) / count(human == pass)`.
- **废图召回率 (Bad-Image Catch Recall: `REJECT`)**:
  `count(human == reject AND imageseal == REJECT) / count(human == reject)` (JSON also includes `bad_image_catch_recall_reject_or_review`). Check the **per-reason breakdown** in the report: physical defects (`blur`, `clipping`, `flat_frame`, `border_collage`, `duplicate`) should be caught at high recall, while semantic defects (`extra_fingers`, `garbled_text`, `face_distortion`) are expected to pass through to your VLM.
- **拒图精确率 (Reject Precision)**:
  `count(human == reject AND imageseal == REJECT) / imageseal_reject`.

## 4. Synthetic Smoke Self-Check (Pipeline Verification Only)

To verify that the scaffold runs end-to-end without real labeled data yet:

```bash
PYTHONPATH=src python3 eval/eval_prefilter.py --smoke-demo --out /tmp/imageseal_eval_smoke
```

The smoke report is stamped `SYNTHETIC_SMOKE_ONLY` and must never be cited as a real-world benchmark.

## 5. Auto-Calibrating Heuristic L1 Thresholds (`--suggest-thresholds`)

For stylized, dark, or domain-specific AI art where default `t2i_batch_hygiene` thresholds over-reject, append `--suggest-thresholds` to emit a ready-to-use `calibrated_policy.yaml` (preserving all base preset gates and rules):

```bash
PYTHONPATH=src python3 eval/eval_prefilter.py \
  --labels ./labels.csv \
  --images-dir ./real_batch \
  --policy t2i_batch_hygiene \
  --out ./eval_report \
  --suggest-thresholds \
  --max-false-reject 0.02
```

This writes `eval_report/calibrated_policy.yaml` tuned to keep false-reject rate on human `pass` samples within `--max-false-reject`.

## 6. Opt-In Live L3 VLM Semantic Benchmark (`eval_vlm_live.py`)

To measure real-world VLM precision, recall, F1, token spend, and latency on semantic defects (extra fingers, floating objects, lighting/shadow contradictions, garbled text):

```bash
GEMINI_API_KEY=... PYTHONPATH=src python3 eval/eval_vlm_live.py \
  --labels ./labels.csv \
  --images-dir ./real_batch \
  --policy story_physics_vlm \
  --provider gemini \
  --max-vlm-calls 50 \
  --out ./vlm_eval
```

Optional overrides: `--model`, `--base-url`, `--check-mode` (`text_logic|physical_logic|text_and_physics|custom`), `--physics-profile` (`photorealistic|product|stylized`), `--prompt`, and `--api-key-env`. Samples hit by `VLM_BUDGET_EXCEEDED`, `VLM_CIRCUIT_OPEN`, `VLM_API_ERROR`, or `JUDGE_UNAVAILABLE` are excluded from TP/FP precision/recall and tracked separately in `vlm_eval_report.json` / `vlm_eval_report.md`.
