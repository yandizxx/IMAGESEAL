"""Imageseal: Deterministic Zero-GPU Physical & Pipeline Hygiene Gate (Image CI)."""

from __future__ import annotations

from imageseal._version import __version__
from imageseal.decision import DecisionEngine, DecisionOutcome, extract_dimensions
from imageseal.dedup import BatchDeduplicator, DedupSignature
from imageseal.gates_batch import BatchConsistencyGate, BatchImageSignature, evaluate_batch_consistency
from imageseal.gates_face import FaceBox, FaceIdentityGate
from imageseal.gates_l1 import GateResult, compute_dhash, hamming_distance
from imageseal.gates_text import OCRBox, TextGate
from imageseal.gates_vlm import VLMJudge, VLMTextLogicJudge
from imageseal.io import (
    ImageDecodeError,
    LoadedImage,
    PathSecurityError,
    SizeMismatchError,
    load_alpha_mask,
    load_image_srgb,
    validate_safe_path,
)
from imageseal.plugins import (
    EvalContext,
    FunctionGatePlugin,
    GatePlugin,
    GateRegistry,
    build_default_registry,
    register_vlm_judge,
)
from imageseal.policy import (
    BatchConsistencyGateConfig,
    BlockinessGateConfig,
    FaceIdentityGateConfig,
    PolicyConfig,
    PolicyError,
    SpectralGridGateConfig,
    VLMJudgeGateConfig,
    list_presets,
    load_policy,
    load_policy_text,
    load_preset,
    validate_vlm_base_url,
)
from imageseal.runner import BatchEvalResult, BatchSummary, evaluate_batch, evaluate_image, run_batch_qa

__all__ = [
    "__version__",
    "BatchConsistencyGate",
    "BatchConsistencyGateConfig",
    "BlockinessGateConfig",
    "BatchEvalResult",
    "BatchImageSignature",
    "BatchDeduplicator",
    "BatchSummary",
    "DecisionEngine",
    "DecisionOutcome",
    "DedupSignature",
    "EvalContext",
    "FaceBox",
    "FaceIdentityGate",
    "FaceIdentityGateConfig",
    "FunctionGatePlugin",
    "GatePlugin",
    "GateRegistry",
    "GateResult",
    "ImageDecodeError",
    "LoadedImage",
    "OCRBox",
    "PathSecurityError",
    "PolicyConfig",
    "PolicyError",
    "SizeMismatchError",
    "SpectralGridGateConfig",
    "TextGate",
    "VLMJudge",
    "VLMJudgeGateConfig",
    "VLMTextLogicJudge",
    "register_vlm_judge",
    "build_default_registry",
    "compute_dhash",
    "evaluate_batch",
    "evaluate_batch_consistency",
    "evaluate_image",
    "extract_dimensions",
    "hamming_distance",
    "list_presets",
    "load_alpha_mask",
    "load_image_srgb",
    "load_policy",
    "load_policy_text",
    "load_preset",
    "run_batch_qa",
    "validate_safe_path",
    "validate_vlm_base_url",
]
