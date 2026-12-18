# Changelog

All notable changes to **Imageseal** are documented in this file.
Note: Policy YAML files declare their independent schema version (`version: "2.0"`), and `qa_report.json` declares `schema_version: "1.0"`.

## v1.7.2 (2026-12-18) — Security, Concurrency, Calibration & Audit Hardening

### Security & Reliability
- **SSRF, DNS-Rebinding & Proxy Hardening (`gates_vlm.py`)**: Hardened `validate_vlm_base_url()` to reject backslashes (`\`), whitespace/control characters, cloud metadata hostnames, and CGNAT `100.64.0.0/10`; eliminated DNS-rebinding TOCTOU via `_PinnedHTTPSConnection` (preserving TLS SNI, `Host` header, 3xx redirect block, response size cap); added `urllib.request.ProxyHandler({})` to `_NO_REDIRECT_OPENER` and enforced DNS loopback checks on `http://` VLM URLs.
- **VLM Concurrency Guardrails (`gates_vlm.py`)**: Moved `_circuit_open`, `max_vlm_calls`, and `_calls_made` charging inside `self._sem` so queued workers stop immediately once the circuit breaker trips, with pre-transport budget refund.
- **Atomic File Open, Pillow Allowlist & Full Symlink-Ancestor Guard (`io.py`, `comfyui_node.py`, `runner.py`, `policy.py`)**: Restricted Pillow decoders to `PNG/JPEG/WEBP/BMP/TIFF` (+ `HEIF`), opened files atomically via `O_RDONLY | O_NOFOLLOW | O_NONBLOCK` + `os.fstat(fd)`, raised dependency floor to `Pillow>=10.3.0`, fixed `I;16S` TIFF mask thresholding, blocked `..` traversal and ancestor symlinks across ComfyUI `model_path`, YAML ONNX paths, `_validate_aux_path`, single-file inputs, and `load_policy`, and prevented `decode_err` routing from copying FIFOs or `>100 MiB` files.
- **Policy Size Cap & YAML Alias Bomb Guard (`policy.py`)**: Added 1 MiB policy size limit and `_NoAliasSafeLoader` to block YAML alias expansion bombs.
- **OWASP LLM01 / LLM05 / LLM10 Sanitization**: Capped `scene_prompt` at 2,000 chars with `<scene_context>` framing and control-char neutralization; bounded VLM `issues` and `summary` with ANSI/control stripping.

### Performance, Calibration & Tooling
- **Bounded L3 Disk Batch Memory (`runner.py`)**: Gated Stage-3 execution on `has_active_l3` and stopped retaining decoded pixel buffers in `stage_items`; Stage 3 short-circuits prior hard-rejected items without disk I/O and reloads passing candidates on demand (`O(workers)` RAM).
- **Automated L1 Calibration & Live VLM Benchmark (`eval/eval_prefilter.py`, `eval/eval_vlm_live.py`)**: Added `--suggest-thresholds` / `--max-false-reject` preserving full preset gates and rules in `calibrated_policy.yaml`; added opt-in `eval_vlm_live.py` with `--max-vlm-calls` cap, fail-closed API-key check, `_check_vlm_judge` validation, `VLM_API_ERROR`/`JUDGE_UNAVAILABLE`/`PLUGIN_ERROR` exclusion from TP/FP scoring, and explicit end-to-end metric scope disclosure.
- **Environment Readiness & Config Wiring (`cli.py`, `policy.py`, `runner.py`, `gates_text.py`, `gates_face.py`)**: Added `imageseal doctor` readiness checks; removed unwired `ONNXEmbeddingConfig.batch_size`; wired `near_duplicate.embedding_verify_threshold` to `l2_gate.embed_image` with fail-closed validation; released `_ocr_lock` before RapidOCR inference; failed closed on 0-face `--cast` reference portraits.
- **CI, Installer & Version Hygiene (`action.yml`, `install.sh`)**: Fixed macOS Bash 3.2 `unbound variable` crash in `install.sh`, added `strategy.job-index` to default GitHub Action artifact names, standardized all package/CLI/Docker/ComfyUI/docs versions to `1.7.2`, and cleaned all CI `ruff` (`E/F/W/I`) violations.

## v1.7.1 (2026-12-17) — Discipline Guardrails Hardening

- **L3 VLM Budget Cap, Concurrency Semaphore & Circuit Breaker**: Added `max_vlm_calls` (`--vlm-max-calls` -> `VLM_BUDGET_EXCEEDED`), `max_concurrency` semaphore (default `4`), and `circuit_breaker_threshold` (default `3` -> `VLM_CIRCUIT_OPEN`), mapped to `action="fix_config"` and non-reroll across `qa_report.json` and `reroll_manifest.jsonl`.
- **Prompt-Injection Framing & Contradiction Escalation**: Framed `scene_prompt` in `<scene_context>` delimiters with an untrusted-data security rule; escalated self-contradictory `PASS` verdicts with non-empty `issues` to `REVIEW` (`verdict_issues_conflict: true`).
- **Auditable Telemetry & Dimensions Parity**: Added `summary.vlm_stats` (`calls`, `skipped_by_prefilter`, `blocked_by_guardrail`, `total_tokens`) to `qa_report.json` and `semantic_quality` to `extract_dimensions()`.
- **Installer Hygiene**: Added `--offline` flag and trailing-slash normalization to `install.sh`.

## v1.7.0 (2026-12-17) — One-Click Deployment Kit

- Added `install.sh` (Linux/macOS virtualenv + optional ComfyUI node symlink + offline smoke check), non-root `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `.env.example`, and injection-safe composite GitHub Action `action.yml`.

## v1.6.0 (2026-12-16) — L3 VLM Visual QA & Physical-Layer Discipline

- **Stdlib-HTTP `VLMJudge`**: Added zero-extra-dependency L3 visual QA (`text_logic`, `physical_logic`, `text_and_physics`, `custom`) with `_NoRedirectHandler` SSRF protection, Gemini `thought: true` filtering, bidirectional PICV reconciliation, and confidence floor (`min_reject_confidence`).
- **3-Stage Dedup-Before-VLM Pipeline**: Executes `L1+L2 -> near_duplicate -> L3 VLM -> batch_consistency` so near-duplicates never waste VLM tokens.
- **Physical-Layer L1 Detectors**: Added phase-invariant 8-phase `blockiness` and native-resolution multi-tile 2D FFT `spectral_grid` artifact detection.

## v1.5.0 (2026-12-16) — Multi-Person CPU-ONNX Face Identity

- Added optional CPU-ONNX `face_identity` gate (`SCRFD/UltraFace + ArcFace`, `--cast`, `multi_person_story_qa` preset) catching intra-frame face cloning (`DUPLICATE_IDENTITY_IN_FRAME`) and cast identity drift (`CHARACTER_IDENTITY_MISMATCH`).

## v1.0.0 (2026-12-15) — Core Deterministic Zero-GPU Image CI Gate

- Initial MIT release: zero-GPU deterministic L1 hygiene (`resolution`, `blur`, `clipping`, `flat_frame`, `noise`, `border_collage`, `near_duplicate`, `mask_lock`, `edge_fringe`, `windowed_ssim`), optional L2 ONNX embedding & OCR watermark plugins, CLI (`imageseal audit`), ComfyUI batch gate node, and offline pre-filter evaluator (`eval/eval_prefilter.py`).
