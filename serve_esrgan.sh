#!/bin/bash
set -euo pipefail

# Real-ESRGAN API server launcher.
#
# Goals:
# - Keep container small: NO auto-download of weights inside container layer.
# - Prefer mounted storage for weights:
#     /nas/zhoubian/models/Real-ESRGAN/weights
# - Allow specifying model_path (like inference_realesrgan.py) but it MUST exist locally.
#
# Start:
#   bash serve_esrgan.sh
#
# Override:
#   PORT=18080 HOST=0.0.0.0 WORKERS=1 bash serve_esrgan.sh
#   MODEL_NAME=RealESRGAN_x4plus MODEL_PATH=/nas/zhoubian/models/Real-ESRGAN/weights/RealESRGAN_x4plus.pth bash serve_esrgan.sh
#
# API:
#   GET  /health
#   GET  /get_model_info
#   POST /upscale       (multipart file + form fields)
#   POST /upscale_json  (base64 json)
#
# Note:
# - face_enhance is per-request: user decides true/false.
# - If face_enhance=true, GFPGAN must be installed and the GFPGAN weights must exist at GFPGAN_MODEL_PATH.

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18080}"
WORKERS="${WORKERS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
URL_ONLY="${URL_ONLY:-1}"

WEIGHTS_DIR="${REALESRGAN_WEIGHTS_DIR:-/nas/zhoubian/models/Real-ESRGAN/weights}"

# Default model selection (can be overridden per request too)
MODEL_NAME="${MODEL_NAME:-RealESRGAN_x4plus}"
MODEL_PATH="${MODEL_PATH:-/nas/zhoubian/models/Real-ESRGAN/weights/RealESRGAN_x4plus.pth}"
WDM_MODEL_PATH="${WDM_MODEL_PATH:-}"   # for realesr-general-x4v3 (wdn path)

GFPGAN_MODEL_PATH="${GFPGAN_MODEL_PATH:-/nas/zhoubian/models/Real-ESRGAN/weights/GFPGANv1.3.pth}"
FACEXLIB_MODEL_ROOTPATH="${FACEXLIB_MODEL_ROOTPATH:-/nas/zhoubian/models/Real-ESRGAN/facexlib}"

TILE="${TILE:-0}"
TILE_PAD="${TILE_PAD:-10}"
PRE_PAD="${PRE_PAD:-0}"
FP32="${FP32:-0}"
GPU_ID="${GPU_ID:-}"
OUTSCALE="${OUTSCALE:-4}"
DENOISE_STRENGTH="${DENOISE_STRENGTH:-0.5}"
DOWNLOAD_TIMEOUT="${DOWNLOAD_TIMEOUT:-20}"
MAX_IMAGE_BYTES="${MAX_IMAGE_BYTES:-$((20*1024*1024))}"

python realesrgan_serve.py \
  --host "${HOST}" \
  --port "${PORT}" \
  --workers "${WORKERS}" \
  --weights-dir "${WEIGHTS_DIR}" \
  --max-concurrency "${MAX_CONCURRENCY}" \
  --gfpgan-model-path "${GFPGAN_MODEL_PATH}" \
  --facexlib-model-rootpath "${FACEXLIB_MODEL_ROOTPATH}" \
  $( [ "${URL_ONLY}" = "1" ] && echo "--url-only" ) \
  --tile "${TILE}" \
  --tile-pad "${TILE_PAD}" \
  --pre-pad "${PRE_PAD}" \
  $( [ "${FP32}" = "1" ] && echo "--fp32" ) \
  ${GPU_ID:+--gpu-id "${GPU_ID}"} \
  --outscale "${OUTSCALE}" \
  --denoise-strength "${DENOISE_STRENGTH}" \
  --download-timeout "${DOWNLOAD_TIMEOUT}" \
  --max-image-bytes "${MAX_IMAGE_BYTES}" \
  --default-model-name "${MODEL_NAME}" \
  ${MODEL_PATH:+--default-model-path "${MODEL_PATH}"} \
  ${WDM_MODEL_PATH:+--default-wdn-model-path "${WDM_MODEL_PATH}"}

