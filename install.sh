#!/usr/bin/env bash
# Imageseal v1.7.2 one-click installer (Linux / macOS)
# Usage:
#   ./install.sh [--profile core|ocr|onnx|all] [--venv .venv] [--comfyui /path/to/ComfyUI] [--offline] [--skip-smoke]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE="core"
VENV_DIR="${SCRIPT_DIR}/.venv"
COMFYUI_DIR=""
SKIP_SMOKE=0
OFFLINE=0
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<'EOF'
Imageseal One-Click Installer

Options:
  --profile <core|ocr|onnx|all>  Dependency profile to install (default: core)
  --venv <path>                  Virtualenv directory (default: ./.venv)
  --comfyui <path>               Optional ComfyUI root dir; links comfyui/imageseal_batch_gate into custom_nodes/
  --python <bin>                 Python 3.10+ interpreter (default: python3)
  --offline                      Skip pip self-upgrade and use local wheel cache (--no-index --no-build-isolation)
  --skip-smoke                   Skip post-install offline smoke self-check
  -h, --help                     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      [[ $# -ge 2 ]] || { echo "Error: --profile requires a value" >&2; exit 1; }
      PROFILE="$2"
      shift 2
      ;;
    --venv)
      [[ $# -ge 2 ]] || { echo "Error: --venv requires a value" >&2; exit 1; }
      VENV_DIR="$2"
      shift 2
      ;;
    --comfyui)
      [[ $# -ge 2 ]] || { echo "Error: --comfyui requires a value" >&2; exit 1; }
      COMFYUI_DIR="$2"
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || { echo "Error: --python requires a value" >&2; exit 1; }
      PYTHON_BIN="$2"
      shift 2
      ;;
    --offline)
      OFFLINE=1
      shift
      ;;
    --skip-smoke)
      SKIP_SMOKE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: Unknown option '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

case "${PROFILE}" in
  core|ocr|onnx|all) ;;
  *)
    echo "Error: Invalid --profile '${PROFILE}' (expected core, ocr, onnx, or all)" >&2
    exit 1
    ;;
esac

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Error: Python interpreter '${PYTHON_BIN}' not found." >&2
  exit 1
fi

"${PYTHON_BIN}" -c 'import sys; assert sys.version_info >= (3, 10), f"Python 3.10+ required, got {sys.version}"'

echo "[imageseal] Creating virtualenv at ${VENV_DIR}..."
"${PYTHON_BIN}" -m venv "${VENV_DIR}"
VENV_PY="${VENV_DIR}/bin/python"
VENV_BIN="${VENV_DIR}/bin"

echo "[imageseal] Installing imageseal (profile=${PROFILE}, offline=${OFFLINE})..."
PIP_FLAGS=()
if [[ "${OFFLINE}" -eq 1 ]]; then
  PIP_FLAGS+=(--no-index --no-build-isolation)
else
  "${VENV_PY}" -m pip install --upgrade pip >/dev/null
fi
if [[ "${PROFILE}" == "core" ]]; then
  "${VENV_PY}" -m pip install ${PIP_FLAGS[@]+"${PIP_FLAGS[@]}"} -e "${SCRIPT_DIR}"
else
  "${VENV_PY}" -m pip install ${PIP_FLAGS[@]+"${PIP_FLAGS[@]}"} -e "${SCRIPT_DIR}[${PROFILE}]"
fi

if [[ -n "${COMFYUI_DIR}" ]]; then
  COMFYUI_DIR="${COMFYUI_DIR%/}"
  CUSTOM_NODES="${COMFYUI_DIR}/custom_nodes"
  if [[ ! -d "${CUSTOM_NODES}" ]]; then
    echo "Error: ComfyUI custom_nodes directory not found at '${CUSTOM_NODES}'" >&2
    exit 1
  fi
  TARGET_LINK="${CUSTOM_NODES}/imageseal_batch_gate"
  SRC_NODE="${SCRIPT_DIR}/comfyui/imageseal_batch_gate"
  if [[ -L "${TARGET_LINK}" || -e "${TARGET_LINK}" ]]; then
    echo "[imageseal] ComfyUI node already exists at ${TARGET_LINK} (skipping overwrite)."
  else
    ln -s "${SRC_NODE}" "${TARGET_LINK}"
    echo "[imageseal] Linked ComfyUI node -> ${TARGET_LINK}"
  fi
fi

if [[ "${SKIP_SMOKE}" -eq 0 ]]; then
  echo "[imageseal] Running offline verification smoke test..."
  "${VENV_BIN}/imageseal" list-presets >/dev/null
  SMOKE_OUT="$(mktemp -d)"
  trap 'rm -rf "${SMOKE_OUT}"' EXIT
  "${VENV_PY}" "${SCRIPT_DIR}/eval/eval_prefilter.py" --smoke-demo --out "${SMOKE_OUT}"
fi

echo ""
echo "[imageseal] Ready! Activate or run directly:"
echo "  ${VENV_BIN}/imageseal audit --input ./in --policy t2i_batch_hygiene --out ./out"
