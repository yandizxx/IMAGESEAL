"""Native ComfyUI custom node for zero-temp-file AIGC batch QA filtering (ImagesealBatchGate)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from imageseal import __version__
from imageseal.io import LoadedImage, check_no_symlink_in_path, validate_safe_path
from imageseal.policy import PolicyConfig, PolicyError, list_presets, load_policy_text, load_preset
from imageseal.runner import SCHEMA_VERSION, evaluate_batch

torch: Any = None
try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


def _to_numpy_batch(tensor_or_arr: Any) -> tuple[np.ndarray, bool]:
    """Convert ComfyUI IMAGE [B,H,W,C] torch.Tensor or np.ndarray to float32 numpy array."""
    is_torch = _TORCH_AVAILABLE and torch is not None and isinstance(tensor_or_arr, torch.Tensor)
    if is_torch:
        t = tensor_or_arr.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        arr = t.numpy()
    else:
        arr = np.asarray(tensor_or_arr)

    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[-1] < 3 or arr.shape[1] <= 0 or arr.shape[2] <= 0:
        raise ValueError(f"Expected non-empty IMAGE batch of shape [B, H, W, 3+], got {arr.shape}")
    return arr, is_torch


def _float_to_uint8_rgb(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, int]:
    rgb = frame[:, :, :3]
    has_alpha = frame.shape[-1] >= 4
    alpha_raw = frame[:, :, 3] if has_alpha else None
    if np.issubdtype(rgb.dtype, np.floating):
        bad_mask = np.any(~np.isfinite(rgb), axis=-1)
        if alpha_raw is not None:
            bad_mask = bad_mask | (~np.isfinite(alpha_raw))
        nan_count = int(np.count_nonzero(bad_mask))
        clean = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0) if nan_count > 0 else rgb
        u8_rgb = np.clip(np.round(clean * 255.0), 0, 255).astype(np.uint8)
        u8_alpha: np.ndarray | None = None
        if alpha_raw is not None:
            clean_a = np.nan_to_num(alpha_raw, nan=0.0, posinf=1.0, neginf=0.0)
            u8_alpha = np.clip(np.round(clean_a * 255.0), 0, 255).astype(np.uint8)
        return u8_rgb, u8_alpha, nan_count
    if rgb.dtype == np.uint16:
        u8_rgb = (rgb >> 8).astype(np.uint8)
        u8_alpha = (alpha_raw >> 8).astype(np.uint8) if alpha_raw is not None else None
        return u8_rgb, u8_alpha, 0
    u8_rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    u8_alpha = np.clip(alpha_raw, 0, 255).astype(np.uint8) if alpha_raw is not None else None
    return u8_rgb, u8_alpha, 0


def _has_yaml_content(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return True
    return False


def _to_mask_list(
    mask_input: Any, batch_size: int, semantics: str
) -> list[np.ndarray] | np.ndarray | None:
    if mask_input is None:
        return None
    if _TORCH_AVAILABLE and torch is not None and isinstance(mask_input, torch.Tensor):
        t_mask = mask_input.detach().cpu()
        if t_mask.dtype == torch.bfloat16:
            t_mask = t_mask.float()
        arr = t_mask.numpy()
    else:
        arr = np.asarray(mask_input)

    def _binarize(m2d: np.ndarray) -> np.ndarray:
        if m2d.dtype == np.bool_ or np.issubdtype(m2d.dtype, np.bool_):
            high = m2d.astype(bool, copy=False)
        elif np.issubdtype(m2d.dtype, np.floating):
            high = m2d > 0.5
        elif m2d.size > 0 and int(np.max(m2d)) <= 1 and int(np.min(m2d)) >= 0:
            high = m2d > 0
        else:
            high = m2d > 127
        return high if semantics == "editable_region" else ~high

    if arr.ndim == 2:
        return _binarize(arr)
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            return _binarize(arr[0])
        if arr.shape[0] != batch_size:
            raise ValueError(
                f"MASK batch size {arr.shape[0]} does not match IMAGE batch size {batch_size} (expected 1 or {batch_size})"
            )
        return [_binarize(arr[i]) for i in range(batch_size)]
    raise ValueError(f"Expected MASK of shape [H, W] or [B, H, W], got {arr.shape}")


def _slice_batch(arr: np.ndarray, indices: list[int], as_torch: bool) -> Any:
    if indices:
        selected = np.ascontiguousarray(arr[indices])
    else:
        selected = np.zeros((0, arr.shape[1], arr.shape[2], arr.shape[3]), dtype=arr.dtype)
    if as_torch and _TORCH_AVAILABLE and torch is not None:
        return torch.from_numpy(selected)
    return selected


class ImagesealBatchGate:
    """ComfyUI node: filters an IMAGE batch tensor in-memory using an Imageseal YAML policy or preset."""

    CATEGORY = "Imageseal/QA"
    FUNCTION = "audit_batch"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "STRING", "STRING", "INT", "INT")
    RETURN_NAMES = (
        "passed_images",
        "rejected_images",
        "passed_indices",
        "rejected_indices",
        "qa_report_json",
        "passed_count",
        "rejected_count",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        preset_names = sorted(list_presets().keys()) + ["custom_yaml"]
        return {
            "required": {
                "images": ("IMAGE",),
                "policy_preset": (preset_names, {"default": "t2i_batch_hygiene"}),
            },
            "optional": {
                "custom_policy_yaml": ("STRING", {"multiline": True, "default": ""}),
                "reference_image": ("IMAGE",),
                "mask": ("MASK",),
                "mask_semantics": (
                    ["from_policy", "foreground_lock", "editable_region"],
                    {"default": "from_policy"},
                ),
                "model_path": ("STRING", {"default": ""}),
                "review_routing": (["rejected", "passed"], {"default": "rejected"}),
            },
        }

    def audit_batch(
        self,
        images: Any,
        policy_preset: str = "t2i_batch_hygiene",
        custom_policy_yaml: str = "",
        reference_image: Any = None,
        mask: Any = None,
        mask_semantics: str | None = None,
        model_path: str = "",
        review_routing: str = "rejected",
    ) -> tuple[Any, Any, str, str, str, int, int]:
        if review_routing not in {"rejected", "passed"}:
            raise ValueError(f"Invalid review_routing '{review_routing}': expected 'rejected' or 'passed'")
        has_custom = _has_yaml_content(custom_policy_yaml)
        if policy_preset == "custom_yaml" or (not policy_preset and has_custom):
            if not has_custom:
                raise PolicyError("policy_preset is 'custom_yaml' but custom_policy_yaml is empty")
            policy: PolicyConfig = load_policy_text(custom_policy_yaml, source_label="comfyui:custom_yaml")
        else:
            policy = load_preset(policy_preset)

        if mask_semantics and mask_semantics != "from_policy":
            if mask_semantics not in {"foreground_lock", "editable_region"}:
                raise ValueError(
                    f"Invalid mask_semantics '{mask_semantics}': expected 'from_policy', 'foreground_lock', or 'editable_region'"
                )
            policy = replace(policy, mask_semantics=mask_semantics)
        if model_path.strip():
            mp = Path(model_path.strip())
            if ".." in mp.parts:
                raise PolicyError(f"model_path must not contain parent traversal '..': {model_path}")
            check_no_symlink_in_path(mp)
            validate_safe_path(mp, base_dir=mp.parent, allow_symlinks=False)
            policy = replace(
                policy,
                onnx_embedding=replace(policy.onnx_embedding, model_path=str(mp)),
            )

        arr, is_torch = _to_numpy_batch(images)
        batch_size, h, w = arr.shape[0], arr.shape[1], arr.shape[2]
        candidates: list[LoadedImage] = []
        for i in range(batch_size):
            u8_rgb, u8_alpha, nan_cnt = _float_to_uint8_rgb(arr[i])
            candidates.append(
                LoadedImage(
                    path=Path(f"frame_{i:04d}.png"),
                    rgb=u8_rgb,
                    width=w,
                    height=h,
                    icc_converted=False,
                    fmt="TENSOR",
                    alpha=u8_alpha,
                    nan_pixel_count=nan_cnt,
                )
            )

        ref_arg: list[LoadedImage] | LoadedImage | None = None
        if reference_image is not None:
            ref_arr, _ = _to_numpy_batch(reference_image)
            if ref_arr.shape[0] not in (1, batch_size):
                raise ValueError(
                    f"reference_image batch size {ref_arr.shape[0]} does not match IMAGE batch size {batch_size} (expected 1 or {batch_size})"
                )
            rh, rw = ref_arr.shape[1], ref_arr.shape[2]
            if ref_arr.shape[0] == 1:
                ref_u8, ref_alpha, ref_nan = _float_to_uint8_rgb(ref_arr[0])
                ref_arg = LoadedImage(
                    path=Path("reference_0000.png"),
                    rgb=ref_u8,
                    width=rw,
                    height=rh,
                    icc_converted=False,
                    fmt="TENSOR",
                    alpha=ref_alpha,
                    nan_pixel_count=ref_nan,
                )
            else:
                ref_list: list[LoadedImage] = []
                for i in range(ref_arr.shape[0]):
                    r_u8, r_alpha, r_nan = _float_to_uint8_rgb(ref_arr[i])
                    ref_list.append(
                        LoadedImage(
                            path=Path(f"reference_{i:04d}.png"),
                            rgb=r_u8,
                            width=rw,
                            height=rh,
                            icc_converted=False,
                            fmt="TENSOR",
                            alpha=r_alpha,
                            nan_pixel_count=r_nan,
                        )
                    )
                ref_arg = ref_list

        mask_arg = _to_mask_list(mask, batch_size, policy.mask_semantics)
        eval_res = evaluate_batch(candidates, policy, references=ref_arg, masks=mask_arg)

        if review_routing == "passed":
            out_passed_indices = sorted(eval_res.passed_indices + eval_res.reviewed_indices)
            out_rejected_indices = list(eval_res.rejected_indices)
        else:
            out_passed_indices = list(eval_res.passed_indices)
            out_rejected_indices = sorted(eval_res.rejected_indices + eval_res.reviewed_indices)

        passed_tensor = _slice_batch(arr, out_passed_indices, as_torch=is_torch)
        rejected_tensor = _slice_batch(arr, out_rejected_indices, as_torch=is_torch)
        passed_idx_str = ",".join(str(i) for i in out_passed_indices)
        rejected_idx_str = ",".join(str(i) for i in out_rejected_indices)

        report_payload = {
            "schema_version": SCHEMA_VERSION,
            "imageseal_version": __version__,
            "policy": policy.name,
            "review_routing": review_routing,
            "summary": {
                "total": eval_res.total,
                "passed": eval_res.passed,
                "reviewed": eval_res.reviewed,
                "rejected": eval_res.rejected,
                "passed_indices": eval_res.passed_indices,
                "reviewed_indices": eval_res.reviewed_indices,
                "rejected_indices": eval_res.rejected_indices,
            },
            "results": list(eval_res.results),
        }
        report_json = json.dumps(report_payload, indent=2, ensure_ascii=False, allow_nan=False)
        return (
            passed_tensor,
            rejected_tensor,
            passed_idx_str,
            rejected_idx_str,
            report_json,
            len(out_passed_indices),
            len(out_rejected_indices),
        )


NODE_CLASS_MAPPINGS = {
    "ImagesealBatchGate": ImagesealBatchGate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImagesealBatchGate": "Imageseal Batch QA Gate",
}
