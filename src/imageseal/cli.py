"""Command-line interface for Imageseal (Headless AIGC Batch Image QA Gate)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

from imageseal import __version__
from imageseal.gates_vlm import validate_vlm_base_url
from imageseal.io import (
    ImageDecodeError,
    validate_safe_path,
)
from imageseal.io import check_no_symlink_in_path as _check_no_symlink_in_path
from imageseal.policy import (
    PolicyConfig,
    PolicyError,
    _check_vlm_judge,
    get_preset_text,
    list_presets,
    load_policy,
    load_preset,
)
from imageseal.runner import run_batch_qa


class _ImagesealArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that emits JSON errors to stderr and exits with code 1 (never colliding with exit 2)."""

    def error(self, message: str) -> NoReturn:
        print(json.dumps({"error": f"CLI argument error: {message}"}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)


def _load_policy_from_arg(policy_arg: str) -> PolicyConfig:
    p = Path(policy_arg)
    if p.is_file():
        return load_policy(p)
    try:
        return load_preset(policy_arg)
    except PolicyError as exc:
        raise PolicyError(f"Policy file or built-in preset not found: {policy_arg}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = _ImagesealArgumentParser(
        prog="imageseal",
        description=f"Imageseal v{__version__}: Headless AIGC Batch Image QA Gate (Image CI).",
    )
    parser.add_argument(
        "--version", action="version", version=f"imageseal {__version__}"
    )
    sub = parser.add_subparsers(dest="command")

    audit = sub.add_parser(
        "audit",
        help="Audit an image or directory of images against a YAML policy or built-in preset.",
    )
    audit.add_argument("--input", required=True, help="Input image file or directory")
    audit.add_argument(
        "--policy",
        required=True,
        help="Path to imageseal.yaml or built-in preset name",
    )
    audit.add_argument(
        "--out", required=True, help="Output directory for pass/, review/, reject/, and reports"
    )
    audit.add_argument(
        "--reference",
        default=None,
        help="Optional reference image file or directory (paired by relative path / filename / stem)",
    )
    audit.add_argument(
        "--mask",
        default=None,
        help="Optional arbitrary Alpha Mask PNG file or directory (paired by relative path / filename / stem)",
    )
    audit.add_argument(
        "--model-path",
        default=None,
        help="Optional local .onnx model path overriding policy.gates.onnx_embedding.model_path (requires onnx_embedding.enabled: true)",
    )
    audit.add_argument(
        "--face-det-model",
        default=None,
        help="Optional local .onnx face detector path overriding policy.gates.face_identity.detector_model_path (requires face_identity.enabled: true)",
    )
    audit.add_argument(
        "--face-rec-model",
        default=None,
        help="Optional local .onnx face recognizer path overriding policy.gates.face_identity.recognizer_model_path (requires face_identity.enabled: true)",
    )
    audit.add_argument(
        "--cast",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help="Repeatable character reference portrait for multi-person cast verification (e.g. --cast HCX=refs/hcx.png --cast ZX=refs/zx.png)",
    )
    audit.add_argument(
        "--mask-semantics",
        choices=["foreground_lock", "editable_region"],
        default=None,
        help="Override policy mask_semantics (default: foreground_lock where Alpha>127 is locked SKU)",
    )
    audit.add_argument(
        "--route",
        choices=["copy", "move", "symlink", "none"],
        default="copy",
        help="Route images into pass/, review/, and reject/ folders (default: copy; note: 'move' modifies input dir)",
    )
    audit.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories inside --input and mirror folder structure in pass/, review/, and reject/",
    )
    audit.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent worker threads for decoding and per-image gate evaluation (default: 1)",
    )
    audit.add_argument(
        "--vlm-provider",
        choices=["gemini", "openai_compat"],
        default=None,
        help="Optional built-in L3 VLM provider overriding policy.gates.vlm_judge.provider (requires vlm_judge.enabled: true)",
    )
    audit.add_argument(
        "--vlm-model",
        default=None,
        help="Optional VLM model name overriding policy.gates.vlm_judge.model (e.g. gemini-2.5-flash, gpt-4o-mini)",
    )
    audit.add_argument(
        "--vlm-base-url",
        default=None,
        help="Optional VLM REST base URL (https:// or http://localhost only) overriding policy.gates.vlm_judge.base_url",
    )
    audit.add_argument(
        "--vlm-api-key-env",
        default=None,
        help="Optional environment variable name holding the VLM API key (default: GEMINI_API_KEY or OPENAI_API_KEY)",
    )
    audit.add_argument(
        "--vlm-check-mode",
        choices=["text_logic", "physical_logic", "text_and_physics", "custom"],
        default=None,
        help="Optional VLM rubric mode overriding policy.gates.vlm_judge.check_mode (requires vlm_judge.enabled: true)",
    )
    audit.add_argument(
        "--vlm-physics-profile",
        choices=["photorealistic", "product", "stylized"],
        default=None,
        help="Optional physics domain profile overriding policy.gates.vlm_judge.physics_profile (requires vlm_judge.enabled: true)",
    )
    audit.add_argument(
        "--vlm-timeout",
        type=float,
        default=None,
        help="Optional VLM HTTP timeout in seconds overriding policy.gates.vlm_judge.timeout_s (requires vlm_judge.enabled: true)",
    )
    audit.add_argument(
        "--vlm-max-calls",
        type=int,
        default=None,
        help="Optional max L3 VLM API calls per batch overriding policy.gates.vlm_judge.max_vlm_calls (requires vlm_judge.enabled: true)",
    )
    audit.add_argument(
        "--prompt",
        default=None,
        help="Optional generation prompt / scene context forwarded to L3 VLM Judge via EvalContext.prompt",
    )
    audit.add_argument(
        "--fail-on-review",
        action="store_true",
        help="Exit with code 2 when any image is routed to REVIEW even if rejected == 0",
    )

    sub.add_parser("list-presets", help="List built-in QA policy presets with descriptions.")

    show_p = sub.add_parser(
        "show-preset", help="Print the raw YAML source of a built-in QA policy preset."
    )
    show_p.add_argument("name", help="Built-in preset name (e.g. ecommerce_bg_swap)")

    doc_p = sub.add_parser(
        "doctor",
        help="Inspect local Python/Pillow floor, optional OCR/ONNX extras, model files, and VLM env readiness (never prints secrets).",
    )
    doc_p.add_argument("--model-path", default=None, help="Optional ONNX embedding model path to validate")
    doc_p.add_argument("--face-det-model", default=None, help="Optional ONNX face detector model path to validate")
    doc_p.add_argument("--face-rec-model", default=None, help="Optional ONNX face recognizer model path to validate")
    doc_p.add_argument(
        "--vlm-api-key-env",
        default="GEMINI_API_KEY",
        help="VLM API key environment variable name to check (boolean presence only; default: GEMINI_API_KEY)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code == 0:
            return 0
        return 1

    if args.command == "list-presets":
        print(json.dumps(list_presets(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "show-preset":
        try:
            print(get_preset_text(args.name), end="")
            return 0
        except PolicyError as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1

    if args.command == "doctor":
        import PIL

        def _parse_ver_tuple(v: str) -> tuple[int, int, int]:
            parts = []
            for tok in v.split(".")[:3]:
                digits = "".join(ch for ch in tok if ch.isdigit())
                parts.append(int(digits) if digits else 0)
            while len(parts) < 3:
                parts.append(0)
            return (parts[0], parts[1], parts[2])

        pil_ver = getattr(PIL, "__version__", "0.0.0")
        pil_ok = _parse_ver_tuple(pil_ver) >= (10, 3, 0)
        extras = {
            "pillow_heif": importlib.util.find_spec("pillow_heif") is not None,
            "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
            "rapidocr": importlib.util.find_spec("rapidocr_onnxruntime") is not None,
        }
        env_var = args.vlm_api_key_env.strip() or "GEMINI_API_KEY"
        vlm_env = {"env_var": env_var, "configured": bool(os.environ.get(env_var, "").strip())}

        models_info: dict[str, dict[str, object]] = {}
        all_models_ok = True
        any_onnx_requested = False
        for key, raw_path in (
            ("model_path", args.model_path),
            ("face_det_model", args.face_det_model),
            ("face_rec_model", args.face_rec_model),
        ):
            if raw_path is None:
                continue
            any_onnx_requested = True
            fp = Path(raw_path)
            try:
                _check_no_symlink_in_path(fp)
                if not fp.exists() and not fp.is_symlink():
                    raise FileNotFoundError(f"Model file not found: {fp}")
                validate_safe_path(fp, base_dir=fp.parent, allow_symlinks=False)
                if not fp.is_file():
                    raise FileNotFoundError(f"Model path is not a regular file: {fp}")
                size_bytes = fp.stat().st_size
                if size_bytes <= 0:
                    raise ValueError(f"Model file is empty (0 bytes): {fp}")
                if not extras["onnxruntime"]:
                    raise RuntimeError("onnxruntime is not installed (install optional extra 'imageseal[onnx]')")
                models_info[key] = {"path": str(fp), "ok": True, "size_bytes": size_bytes}
            except (PolicyError, ImageDecodeError, FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
                models_info[key] = {"path": str(fp), "ok": False, "error": str(exc)}
                all_models_ok = False

        onnx_ok = (not any_onnx_requested) or extras["onnxruntime"]
        ready = pil_ok and all_models_ok and onnx_ok
        payload = {
            "imageseal_version": __version__,
            "python": sys.version.split()[0],
            "pillow": {"version": pil_ver, "min_required": "10.3.0", "meets_floor": pil_ok},
            "extras": extras,
            "vlm_env": vlm_env,
            "models": models_info,
            "ready": ready,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if ready else 1

    if args.command == "audit":
        try:
            policy = _load_policy_from_arg(args.policy)
            def _validate_cli_file(raw_path: str, label: str) -> Path:
                fp = Path(raw_path)
                _check_no_symlink_in_path(fp)
                if not fp.exists() and not fp.is_symlink():
                    raise FileNotFoundError(f"{label} not found: {fp}")
                validate_safe_path(fp, base_dir=fp.parent, allow_symlinks=False)
                if not fp.is_file():
                    raise FileNotFoundError(f"{label} must be a regular file: {fp}")
                return fp

            if args.model_path is not None:
                if not policy.onnx_embedding.enabled:
                    raise PolicyError(
                        "--model-path was provided, but policy.gates.onnx_embedding.enabled is false. "
                        "Use a policy with onnx_embedding enabled (e.g. character_consistency) or enable it in YAML."
                    )
                mp = _validate_cli_file(args.model_path, "ONNX model file")
                policy = replace(
                    policy,
                    onnx_embedding=replace(
                        policy.onnx_embedding, model_path=str(mp)
                    ),
                )
            if args.face_det_model is not None or args.face_rec_model is not None:
                if not policy.face_identity.enabled:
                    raise PolicyError(
                        "--face-det-model / --face-rec-model were provided, but policy.gates.face_identity.enabled is false. "
                        "Use a policy with face_identity enabled (e.g. multi_person_story_qa) or enable it in YAML."
                    )
                fi_cfg = policy.face_identity
                if args.face_det_model is not None:
                    mp = _validate_cli_file(args.face_det_model, "Face ONNX model file (--face-det-model)")
                    fi_cfg = replace(fi_cfg, detector_model_path=str(mp))
                if args.face_rec_model is not None:
                    mp = _validate_cli_file(args.face_rec_model, "Face ONNX model file (--face-rec-model)")
                    fi_cfg = replace(fi_cfg, recognizer_model_path=str(mp))
                policy = replace(policy, face_identity=fi_cfg)

            cast_map: dict[str, Path] | None = None
            if args.cast:
                if not policy.face_identity.enabled:
                    raise PolicyError(
                        "--cast was provided, but policy.gates.face_identity.enabled is false. "
                        "Use a policy with face_identity enabled (e.g. multi_person_story_qa) or enable it in YAML."
                    )
                cast_map = {}
                for entry in args.cast:
                    if "=" not in entry:
                        raise PolicyError(f"Invalid --cast format '{entry}': expected NAME=PATH")
                    cname, cpath_raw = entry.split("=", 1)
                    cname = cname.strip()
                    cpath_raw = cpath_raw.strip()
                    if not cname or not cpath_raw:
                        raise PolicyError(f"Invalid --cast format '{entry}': NAME and PATH must be non-empty")
                    if cname in cast_map:
                        raise PolicyError(f"Duplicate --cast character name: '{cname}'")
                    cast_map[cname] = _validate_cli_file(cpath_raw, f"Cast reference '{cname}'")

            if any(
                v is not None
                for v in (args.vlm_provider, args.vlm_model, args.vlm_base_url, args.vlm_api_key_env, args.vlm_check_mode, args.vlm_physics_profile, args.vlm_timeout, args.vlm_max_calls)
            ):
                if not policy.vlm_judge.enabled:
                    raise PolicyError(
                        "--vlm-provider / --vlm-model / --vlm-base-url / --vlm-api-key-env / --vlm-check-mode / --vlm-physics-profile / --vlm-timeout / --vlm-max-calls were provided, "
                        "but policy.gates.vlm_judge.enabled is false. "
                        "Use a policy with vlm_judge enabled (e.g. story_text_logic_vlm or story_physics_vlm) or enable it in YAML."
                    )
                vlm_cfg = policy.vlm_judge
                if args.vlm_provider is not None:
                    vlm_cfg = replace(vlm_cfg, provider=args.vlm_provider)
                if args.vlm_model is not None:
                    vlm_cfg = replace(vlm_cfg, model=args.vlm_model)
                if args.vlm_base_url is not None:
                    vlm_cfg = replace(vlm_cfg, base_url=validate_vlm_base_url(args.vlm_base_url))
                if args.vlm_api_key_env is not None:
                    vlm_cfg = replace(vlm_cfg, api_key_env=args.vlm_api_key_env)
                if args.vlm_check_mode is not None:
                    vlm_cfg = replace(vlm_cfg, check_mode=args.vlm_check_mode)
                if args.vlm_physics_profile is not None:
                    vlm_cfg = replace(vlm_cfg, physics_profile=args.vlm_physics_profile)
                if args.vlm_timeout is not None:
                    if args.vlm_timeout <= 0:
                        raise PolicyError("--vlm-timeout must be > 0")
                    vlm_cfg = replace(vlm_cfg, timeout_s=float(args.vlm_timeout))
                if args.vlm_max_calls is not None:
                    if args.vlm_max_calls < 1:
                        raise PolicyError("--vlm-max-calls must be >= 1")
                    vlm_cfg = replace(vlm_cfg, max_vlm_calls=int(args.vlm_max_calls))
                _check_vlm_judge(vlm_cfg)
                policy = replace(policy, vlm_judge=vlm_cfg)

            if args.mask_semantics is not None:
                policy = replace(policy, mask_semantics=args.mask_semantics)

            if args.workers < 1:
                raise PolicyError("--workers must be >= 1")
            if args.prompt is not None and not (policy.vlm_judge.enabled and policy.vlm_judge.provider != "none"):
                sys.stderr.write(
                    "[imageseal] WARNING: --prompt requires an injected external VLM/Judge hook (or --vlm-provider); "
                    "CLI deterministic L1/L2 gates do not evaluate text prompts.\n"
                )
            summary = run_batch_qa(
                input_path=args.input,
                output_dir=args.out,
                policy=policy,
                reference_path=args.reference,
                mask_path=args.mask,
                route_mode=args.route,
                recursive=args.recursive,
                workers=args.workers,
                prompts=args.prompt,
                cast_references=cast_map,
            )
        except (PolicyError, ImageDecodeError, FileNotFoundError, ValueError, OSError) as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1

        print(
            json.dumps(
                {
                    "policy": policy.name,
                    "total": summary.total,
                    "passed": summary.passed,
                    "reviewed": summary.reviewed,
                    "rejected": summary.rejected,
                    "passed_indices": summary.passed_indices,
                    "reviewed_indices": summary.reviewed_indices,
                    "rejected_indices": summary.rejected_indices,
                    "report": str(summary.report_path),
                    "reroll_manifest": str(summary.manifest_path),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        if summary.rejected > 0 or (args.fail_on_review and summary.reviewed > 0):
            return 2
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
