---
name: imageseal
description: Cheap deterministic zero-GPU pre-filter before VLM image review (Imageseal v1.7.2), with phase-invariant L1 8x8 blockiness & native-res 2D FFT spectral grid detectors, CPU-ONNX multi-person face identity (SCRFD/UltraFace + ArcFace, --cast), and stdlib-HTTP L3 VLMJudge text & atomic physics logic auditing (story_text_logic_vlm, story_physics_vlm, dedup-before-VLM short-circuit, PICV reconciliation, budget cap/circuit breaker/semaphore, DNS-rebinding/CGNAT SSRF & OWASP LLM01/05/10 hardening, Pillow decoder allowlist/FIFO guard, physics_profile). Triggers on imageseal, VLM 预过滤, 审图前预筛, 批量废图过滤, 图片文字逻辑, 物理逻辑审查, 物理层纪律, t2i_batch_hygiene, multi_person_story_qa, story_text_logic_vlm, story_physics_vlm, face_identity, eval_prefilter. Do NOT use for single-photo retouching or film grading (use less-reroll).
---

# Imageseal v1.7.2

Imageseal is a deterministic, zero-GPU pre-filter (`PASS` / `REVIEW` / `REJECT`) placed in front of expensive VLM image review pipelines, with optional CPU-ONNX multi-person face identity and stdlib-HTTP L3 `VLMJudge` auditing.

## Real Capabilities & Boundaries
- **Deterministic L1 Core (`Pillow`, `numpy`, `PyYAML`)**: catches NaN/Inf pixels, flat/collapsed frames, resolution/aspect mismatches, blown highlights & crushed shadows, resolution-normalized noise-decoupled blur (`normalize_size=512`), luma+chroma high-ISO noise, sharp letterbox borders (with inner-edge step verification), multi-pixel collage gutters (up to 32px), color cast, alpha hygiene, mask-guided `mask_lock` / `edge_fringe` (requires explicit `--mask` and `--reference`), `windowed_ssim`, dHash/SSIM `near_duplicate` dedup, `BatchConsistencyGate`, plus opt-in `blockiness` (phase-invariant 8-offset 8×8 JPEG ratio, `EXCESSIVE_BLOCKINESS`) and `spectral_grid` (native-resolution multi-tile 2D FFT peak z-score, `PERIODIC_GRID_ARTIFACT`, defaults to `REVIEW` unless `hard_reject: true`).
- **Optional L2 Plugins (Fail-Closed)**:
  - `FaceIdentityGate` (`imageseal[onnx]`, opt-in via `multi_person_story_qa`): Check A catches intra-frame face cloning (`DUPLICATE_IDENTITY_IN_FRAME`), Check B verifies exact Hungarian 1-to-1 `--cast NAME=PATH` identity (`CHARACTER_IDENTITY_MISMATCH`). Supports InsightFace **SCRFD** (6/9-output + 5-pt Umeyama alignment), **UltraFace** (2-output), and `xyxy_score` (1-output) paired with 112×112 ArcFace/SFace ONNX recognizers.
  - `TextGate` (`imageseal[ocr]`) and `ONNXEmbeddingGate` (`imageseal[onnx]`).
- **Optional L3 Built-in VLM Judge (`VLMJudge` in `gates_vlm.py`, zero extra deps)**:
  - Opt-in via `story_text_logic_vlm` or `story_physics_vlm` (`--vlm-provider gemini|openai_compat`; `VLMTextLogicJudge` retained as backward-compatible alias).
  - **Three-stage short-circuit**: Stage 1 (`L1`+`L2`) → Stage 2 (`near_duplicate`) → Stage 3 (`L3` VLM). Any image rejected by L1, L2, or `near_duplicate` skips VLM (`0` API calls) when `skip_if_l1_rejected: true`.
  - **Modes & Profiles**: `text_logic` (`IN_IMAGE_TEXT_GARBLED`, `IN_IMAGE_TEXT_LOGIC_ERROR`), `physical_logic` (`PHYSICS_GRAVITY_CONTACT`, `PHYSICS_ANATOMY_FUNCTION`, `PHYSICS_LIGHTING_SHADOW`, `PHYSICS_PERSPECTIVE_REFLECTION`), `text_and_physics`, and `custom` (requires non-empty `system_prompt`, preserves `[A-Z0-9_]+` custom codes). Supports `physics_profile: photorealistic | product | stylized`, bidirectional Programmatic Issue-Check Verification (PICV), Seen-but-Overruled conflict escalation, `min_reject_confidence: 0.75` selective abstention, and conservative soft-geometry `REVIEW` capping (`strict_physics_reject: false`).
  - **Security & Reliability**: API keys strictly from `os.environ`, disables HTTP 3xx SSRF redirects, blocks private/link-local/userinfo URLs, filters Gemini 2.5 Flash `thought: true` parts, retries transient 429/5xx, and fails closed to `JUDGE_UNAVAILABLE` / `VLM_API_ERROR` with `action="fix_config"`.

## Presets (Policy Schema `2.0`)
- `t2i_batch_hygiene` — Zero-reference L1 T2I hygiene + dedup
- `multi_person_story_qa` — Full L1 T2I hygiene + optional ONNX `face_identity` (Check A clone + Check B `--cast`)
- `story_text_logic_vlm` — L1 + dedup + opt-in L3 `VLMJudge` (`check_mode: text_logic`, pass `--vlm-provider`)
- `story_physics_vlm` — L1 + dedup + opt-in L3 `VLMJudge` (`check_mode: physical_logic`, PICV + confidence floor + `physics_profile`, pass `--vlm-provider`)
- `ecommerce_bg_swap` — Requires `--mask` and `--reference`; `foreground_lock`, `locked_only` blur/clipping, `windowed_ssim`, `edge_fringe`
- `character_consistency` — L1 hygiene + required `--model-path` and `--reference` ONNX embedding cosine check
- `brand_consistency` — L1 hygiene + color cast + `batch_consistency` + fail-closed OCR
- `creative_art` — Relaxed artistic L1 hygiene + dedup
- `social_media_content` — Feed L1 hygiene + fail-closed `forbid_corner_watermarks`

## CLI & Eval Usage
```bash
imageseal audit --input ./in --policy t2i_batch_hygiene --out ./out --workers 4
imageseal audit --input ./in --policy multi_person_story_qa --face-det-model ./det_10g.onnx --face-rec-model ./w600k_r50.onnx --cast HCX=./refs/hcx.png --cast ZX=./refs/zx.png --out ./out --workers 4
GEMINI_API_KEY=... imageseal audit --input ./in --policy story_text_logic_vlm --vlm-provider gemini --vlm-model gemini-2.5-flash --prompt "Storefront sign reads OPEN" --out ./out
GEMINI_API_KEY=... imageseal audit --input ./in --policy story_physics_vlm --vlm-provider gemini --vlm-check-mode text_and_physics --vlm-physics-profile stylized --vlm-timeout 30 --out ./out
imageseal list-presets
imageseal show-preset story_physics_vlm
PYTHONPATH=src python3 eval/eval_prefilter.py --smoke-demo --out /tmp/eval_smoke
```

## Known Limitations
- Semantic defects (fingers/floating/shadows/garbled text) require opt-in L3 VLM (`eval/eval_vlm_live.py`).
- L2 `face_identity` and `text` OCR require external ONNX/RapidOCR weights (`imageseal doctor`).
- For dark/stylized art, use `creative_art` or run `eval/eval_prefilter.py --suggest-thresholds` on 100–200 real images.
