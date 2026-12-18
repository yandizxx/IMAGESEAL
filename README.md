# Imageseal v1.7.2

<p align="center">
  <img src="assets/imageseal-logo.jpg" alt="Imageseal logo" width="240" />
</p>

**Cheap Deterministic Zero-GPU Pre-Filter Before Expensive VLM Image Review（VLM 审图前的廉价预过滤层）**

Imageseal runs deterministic, zero-GPU CPU rules (Pillow + NumPy) to drop obvious physical, pipeline, and near-duplicate junk *before* images ever reach an expensive VLM API—cutting token and review spend while providing an optional stdlib-HTTP L3 VLM judge (`VLMJudge`) for surviving frames.

> **Explicit Scope & Boundary（明确边界）**
> - **Zero-GPU L1/L2 Core (default)**: catches physical & pipeline failures—blur, highlight/shadow clipping, flat/blank frames, luma+chroma noise, black letterbox bars / collage gutters, near-duplicates, alpha-mask leaks/fringing, optional 8×8 JPEG `blockiness` & native-resolution 2D FFT `spectral_grid`, optional CPU-ONNX face identity (`--cast`), and batch color/composition outliers.
> - **Opt-in L3 VLM Judge (`story_text_logic_vlm`, `story_physics_vlm`)**: semantic/anatomical defects such as **extra/fused fingers, floating/clipping objects, conflicting shadows, or garbled AI text** are NOT handled by zero-GPU L1 rules; they are audited only when you opt in to the built-in L3 `VLMJudge` (`--vlm-provider gemini|openai_compat`) or inject your own `vlm_judge` hook *after* L1/L2 + `near_duplicate` pre-filtering.
> - **No unverified numbers**: Imageseal does not claim a universal filter rate or false-reject rate out of the box. Measure both on **100–200 of your own labeled images** using [`eval/eval_prefilter.py`](eval/README.md) before quoting numbers.

## Core Six-Piece Contract（核心六件套）

| Pillar | What You Get Out of the Box |
| :--- | :--- |
| **1. 确定性 (Deterministic Zero-GPU Core)** | Pure CPU Pillow + NumPy rules with zero mandatory model weights; identical image + policy YAML always yields identical scores, reason codes, and verdicts. |
| **2. 三态分流 (Three-Way Routing)** | Routes every batch into `pass/` (send to VLM / delivery), `review/` (borderline or degraded-gate queue, created when needed), and `reject/` (obvious junk dropped before VLM spend). |
| **3. CI 退出码 (CI Exit Codes)** | `0` = all pass (or review-only without `--fail-on-review`); `1` = CLI, policy, path-security, or I/O error; `2` = at least one `REJECT` (or `REVIEW` with `--fail-on-review`). |
| **4. 报告格式 (Structured Reports)** | Machine-readable `qa_report.json` (per-image gate metrics, reason codes, summary counts) and `reroll_manifest.jsonl` (actionable `reroll` / `review` / `fix_config` / `fix_input` manifest). |
| **5. 三段式批次调度 (Three-Stage Pipeline)** | Stage 1 runs L1+L2 per-image gates → Stage 2 runs `near_duplicate` dedup → Stage 3 runs L3 `vlm_judge` (skipping L1/L2/duplicate rejects with `0` API calls) → Stage 4 runs `batch_consistency`. |
| **6. Fail-Closed 安全兜底** | Missing optional runtimes (`imageseal[ocr]`, `imageseal[onnx]`), missing VLM provider/key, or API errors never silently `SKIP`—they emit a `stderr` warning and route to `REVIEW` (`REJECT` if `required: true`) with `action="fix_config"`. |

![Synthetic Demo Contact Sheet](examples/demo_contact_sheet.png)
*(Illustrative synthetic contact sheet; run `examples/run_demo.py` to execute the 3-image CLI/JSON pipeline smoke demo—not a production filter-rate or accuracy benchmark.)*

## Measure Before Claiming: Labeled Pre-Filter Evaluation Scaffold (`eval/`)

After installing core dependencies (`pip install .`), annotate **100–200 real outputs** from your own pipeline (`pass` / `reject` + `reason`) and run the built-in evaluation scaffold from a source checkout to measure **砍掉率 (Strict Drop Rate)** and **误杀率 (False-Reject Rate)**:

```bash
# 1. Generate a blank CSV template from your 100-200 real generated images
PYTHONPATH=src python3 eval/eval_prefilter.py \
  --init-template --images-dir ./real_batch --out ./labels.csv

# 2. Fill in human_label (pass | reject) and reason (e.g. blur, extra_fingers, clipping)
# 3. Run pre-filter evaluation and emit prefilter_eval_report.md + prefilter_eval_report.json
PYTHONPATH=src python3 eval/eval_prefilter.py \
  --labels ./labels.csv --images-dir ./real_batch \
  --policy t2i_batch_hygiene --out ./eval_out
```

See [`eval/README.md`](eval/README.md) for the full annotation schema, metric formulas, and `--smoke-demo` self-check.

## Honest Gate Matrix: Default-On vs. Optional Runtimes vs. Built-in L3 VLM

| Gate / Capability | Default Status | External Weights Needed? | Behavior When Dependency/Hook Missing |
| :--- | :--- | :--- | :--- |
| **L1 Core Pre-Filter** (`resolution`, `blur`, `clipping`, `flat_frame`, `noise`, `border_collage`, `near_duplicate`) | **On by default** (`t2i_batch_hygiene`) | **No** (Zero GPU: Pillow + NumPy) | Always runs. `blur` uses `normalize_size=512` + 3×3 Gaussian pre-filter; `noise` includes luma + chroma (`Cb`/`Cr`); `border_collage` enforces inner-edge step + symmetric letterbox/pillarbox + up-to-32px collage gutters; `near_duplicate` runs *before* L3 VLM to prevent duplicate token burn. |
| **L1 Opt-in Physical Signal Gates** (`blockiness`, `spectral_grid`) | **Off by default** (enable in custom YAML) | **No** (Zero GPU) | `blockiness` (`EXCESSIVE_BLOCKINESS`): phase-invariant 8-offset 8×8 JPEG ratio; `spectral_grid` (`PERIODIC_GRID_ARTIFACT`): native-resolution multi-tile 2D FFT high-frequency peak z-score (defaults to `REVIEW` unless `hard_reject: true`; `REVIEW` does not short-circuit VLM). |
| **L1 Mask / Cutout / Color** (`mask_lock`, `edge_fringe`, `windowed_ssim`, `transparent_bg`, `color_cast`) | **Preset-dependent** (`ecommerce_bg_swap`, `brand_consistency`) | **No** (Zero GPU) | `ecommerce_bg_swap` requires both explicit `--mask` and `--reference` (does not auto-extract RGBA alpha as a mask). |
| **L2 Batch Consistency** (`batch_consistency`) | **On in `brand_consistency`** | **No** for color/composition; **Optional `.onnx`** for embedding | Color histogram (`min_color_outlier_dist: 0.15` floor) + composition run zero-GPU; runs strictly *after* `near_duplicate` dedup. |
| **L2 Watermark / OCR** (`text`) | **On in `social_media_content`, `brand_consistency`** | **Yes**: `pip install ".[ocr]"` (`rapidocr-onnxruntime`) | **Fail-closed**: emits `stderr` warning and routes to **`REVIEW`** (`REJECT` if `required: true`), `action="fix_config"`. |
| **L2 Entity Embedding** (`onnx_embedding`) | **On in `character_consistency`** | **Yes**: `pip install ".[onnx]"` + local `--model-path` | **Fail-closed**: emits `stderr` warning and routes to **`REVIEW`** (`required: false`) or **`REJECT` / `PolicyError`** (`required: true`). |
| **L2 Multi-Person Face Identity** (`face_identity`) | **On in `multi_person_story_qa`** | **Yes**: `pip install ".[onnx]"` + `--face-det-model` (SCRFD 6/9-out, UltraFace 2-out, or `xyxy_score`) & `--face-rec-model` (112×112 ArcFace/SFace) + optional `--cast NAME=PATH` | **Fail-closed**: unrecognized detector outputs fail closed to **`INFERENCE_ERROR`**; missing runtime/models warns once on `stderr` and routes to **`REVIEW`** (`required: false`) or **`PolicyError`/`REJECT`** (`required: true`). |
| **L3 Built-in VLM Judge** (`vlm_judge` / `VLMJudge`) | **On in `story_text_logic_vlm`, `story_physics_vlm`** (ships with `provider: none`; pass `--vlm-provider`) | **Zero extra packages** (stdlib HTTP): `GEMINI_API_KEY` (`gemini`) or `OPENAI_API_KEY` (`openai_compat`), or custom `vlm_judge=` hook | **Short-circuit + PICV + Fail-closed**: L1/L2/`near_duplicate` rejects skip VLM (`0` API calls). Programmatic Issue-Check Verification (PICV), Seen-but-Overruled escalation, and `min_reject_confidence: 0.75` abstention guard verdicts. Blocks HTTP 3xx SSRF redirects and private IPs. Missing provider/key returns `JUDGE_UNAVAILABLE`; API errors return `VLM_API_ERROR` with `action="fix_config"`. |


## Known Limitations & Validation Boundaries（已知边界与实测说明）

1. **Semantic defects require opt-in L3 VLM (`VLMJudge`)**: Extra/fused fingers, floating objects, lighting/shadow contradictions, and garbled in-image text cannot be detected by zero-GPU L1 pixel math. Measure real-world VLM precision/recall on your own model & prompt set via `GEMINI_API_KEY=... PYTHONPATH=src python3 eval/eval_vlm_live.py --labels ./labels.csv --images-dir ./real_batch --policy story_physics_vlm --provider gemini --max-vlm-calls 50 --out ./vlm_eval`.
2. **L2 Face Identity & OCR require external ONNX / RapidOCR weights**: The MIT repo intentionally ships zero binary weights. Run `imageseal doctor --face-det-model ... --face-rec-model ...` after `pip install ".[onnx]"` or `pip install ".[ocr]"` to verify local runtime and model readiness before production runs.
3. **Heuristic L1 thresholds on stylized or low-key art**: Default `t2i_batch_hygiene` thresholds target general photorealistic/commercial batches and may over-reject dark, high-contrast, or painterly styles. Switch to `--policy creative_art` or calibrate on 100–200 labeled real samples with `PYTHONPATH=src python3 eval/eval_prefilter.py --labels ./labels.csv --images-dir ./real_batch --policy t2i_batch_hygiene --out ./eval_report --suggest-thresholds --max-false-reject 0.02` to emit a domain-tuned `calibrated_policy.yaml`.

## One-Click Deployment（一键部署）

- **Local CLI + Optional ComfyUI (`install.sh`)**:
```bash
./install.sh --profile core                                # Zero-GPU L1 + L3 VLM (creates .venv + offline smoke check)
./install.sh --profile onnx --comfyui /path/to/ComfyUI     # Adds ONNX face/embedding extras & links ComfyUI batch gate node
```
- **Docker / Team Batch (`Dockerfile` + `docker-compose.yml`)**:
```bash
cp .env.example .env   # Fill GEMINI_API_KEY / OPENAI_API_KEY only if using L3 VLM presets
docker compose run --rm imageseal audit --input /data/in --policy story_physics_vlm --vlm-provider gemini --out /data/out
```
- **GitHub Actions Image CI (`action.yml`)**:
```yaml
- uses: ./   # or yandizxx/IMAGESEAL@v1.7.2
  with:
    input_dir: ./generated_batch
    policy: t2i_batch_hygiene
    out_dir: ./imageseal_out
```

## Quickstart

```bash
pip install .                     # Zero-GPU deterministic pre-filter core (Pillow, NumPy, PyYAML)
pip install ".[ocr]"              # Optional: RapidOCR watermark/text gate
pip install ".[onnx]"             # Optional: ONNX embedding & face identity gate
pip install ".[all]"              # Optional: HEIF + OCR + ONNX

# 1. Run cheap zero-GPU pre-filter before sending pass/ to your downstream VLM
imageseal audit --input ./generated_batch --policy t2i_batch_hygiene --out ./qa_output --workers 4

# 2. Multi-person face clone + --cast 1-to-1 identity check (SCRFD + ArcFace ONNX)
imageseal audit --input ./story_stills --policy multi_person_story_qa \
  --face-det-model ./models/det_10g.onnx --face-rec-model ./models/w600k_r50.onnx \
  --cast HCX=./refs/hcx.png --cast ZX=./refs/zx.png --out ./qa_output --workers 4

# 3. Built-in L3 VLM in-image text logic audit (Gemini or OpenAI-compatible; skips L1/dedup rejects)
GEMINI_API_KEY=... imageseal audit --input ./story_stills --policy story_text_logic_vlm \
  --vlm-provider gemini --vlm-model gemini-2.5-flash --prompt "Storefront sign reads OPEN" --out ./qa_output

# 4. Built-in L3 VLM atomic physics logic audit (with domain profile: photorealistic | product | stylized)
GEMINI_API_KEY=... imageseal audit --input ./story_stills --policy story_physics_vlm \
  --vlm-provider gemini --vlm-check-mode text_and_physics --vlm-physics-profile stylized \
  --vlm-timeout 30 --out ./qa_output

imageseal list-presets
imageseal show-preset story_physics_vlm
```

## Built-in Presets (Policy Schema `2.0`)

| Preset | Default-On Gates & External Requirements |
| :--- | :--- |
| `t2i_batch_hygiene` | **Zero-weight L1**: resolution, normalized noise-decoupled blur, clipping, flat frame, luma+chroma noise (`<= 6.5`), symmetric border + collage gutters, dHash dedup. |
| `multi_person_story_qa` | **L1 + Optional Face Identity ONNX**: full `t2i_batch_hygiene` L1 + `face_identity` (Check A intra-frame clone `DUPLICATE_IDENTITY_IN_FRAME`, Check B exact Hungarian 1-to-1 `--cast` verification `CHARACTER_IDENTITY_MISMATCH`). |
| `story_text_logic_vlm` | **L1 + Dedup + Opt-in L3 VLM Text Logic**: drops L1 & duplicate junk first (`0` API calls), then audits surviving frames for `IN_IMAGE_TEXT_GARBLED` and `IN_IMAGE_TEXT_LOGIC_ERROR` (pass `--vlm-provider gemini|openai_compat`). |
| `story_physics_vlm` | **L1 + Dedup + Opt-in L3 VLM Atomic Physics**: drops L1 & duplicate junk first (`0` API calls), then audits `PHYSICS_GRAVITY_CONTACT`, `PHYSICS_ANATOMY_FUNCTION`, `PHYSICS_LIGHTING_SHADOW`, and `PHYSICS_PERSPECTIVE_REFLECTION` with PICV reconciliation, `min_reject_confidence: 0.75`, and conservative soft-geometry `REVIEW` capping (pass `--vlm-provider`). |
| `ecommerce_bg_swap` | **Zero-weight L1 + Mask/Ref**: requires `--mask` and `--reference`; `foreground_lock` (2px feather tolerance), `locked_only` blur (with seam erosion) & clipping, `windowed_ssim`, mask-guided `edge_fringe`. |
| `character_consistency` | **L1 + Required ONNX**: physical hygiene + `onnx_embedding` (`required: true`, CLIP mean/std 224px; pass local `--model-path` and `--reference`). |
| `brand_consistency` | **L1 + Batch + Optional OCR**: hygiene, `color_cast`, `batch_consistency` (color distance floor `0.15` + composition), and `text` watermark scan (fail-closed `REVIEW` if `imageseal[ocr]` absent). |
| `creative_art` | **Relaxed Zero-weight L1**: catches collapsed frames, collages, and duplicates without penalizing dark/high-contrast art. |
| `social_media_content` | **L1 + Fail-closed OCR**: feed hygiene + `forbid_corner_watermarks: true` (routes to `REVIEW` + `stderr` warning if `imageseal[ocr]` absent). |

## Connecting Your Downstream VLM (Two Patterns)

1. **Built-in L3 `VLMJudge` (CLI or SDK)**: Use `--policy story_physics_vlm --vlm-provider gemini` (or `openai_compat`), or instantiate `VLMJudge(policy.vlm_judge)` directly. `evaluate_image()`, `evaluate_batch()`, and `run_batch_qa()` all resolve built-in VLM configs automatically.
2. **Custom in-process `vlm_judge` hook**: Pass your own callable into `evaluate_batch(..., vlm_judge=...)` or `register_vlm_judge(registry, fn)` (both honor `skip_if_l1_rejected: true`):

```python
from pathlib import Path
from imageseal import GateResult, evaluate_batch, load_image_srgb, load_preset

images = [load_image_srgb(p) for p in sorted(Path("./generated_batch").glob("*.png"))]

def my_vlm_judge(ctx):
    return GateResult(gate="vlm_judge", status="PASS", hard_gate=True, message="VLM check passed")

result = evaluate_batch(
    images,
    load_preset("t2i_batch_hygiene"),
    prompts=["product photo"] * len(images),
    vlm_judge=my_vlm_judge,
)
```

## Development & Tests

```bash
pip install -e ".[dev]"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -v
```
