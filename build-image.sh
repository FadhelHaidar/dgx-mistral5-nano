#!/usr/bin/env bash
# Builds the custom vLLM image on dgx-1 from vllm-build/ (Mistral fork + sojufx SM121 patches + Ray)
# and optionally ships the image to dgx-2 over ConnectX-7.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"
BUILD_DIR="$SCRIPT_DIR/vllm-build"
ENGINE_DIR="$BUILD_DIR/engine"
FORK_REPO="https://github.com/mistral/Mistral5-NemoChonk-Preview"
FORK_COMMIT="16916ca8d880553d3fa46e40715654c1b6d2f2c3"

# Load .env without overwriting variables passed on the command line.
if [[ -f "$ENV_FILE" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ "$line" =~ ^[[:space:]]*(#.*)?$ ]] && continue
    [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    key="${BASH_REMATCH[1]}"
    val="${BASH_REMATCH[2]}"
    if [[ "$val" =~ ^\"(.*)\"$ || "$val" =~ ^\'(.*)\'$ ]]; then
      val="${BASH_REMATCH[1]}"
    fi
    [[ -z "${!key+x}" ]] && export "$key=$val"
  done < "$ENV_FILE"
fi

FINAL_TAG="${FINAL_TAG:-vllm-nemochonk-nvfp4:sm121-local}"
SYNC_HOST="${SYNC_HOST:-${WORKER_IP:-}}"
SYNC="${SYNC:-1}"

if [[ "$SYNC" == "1" && -z "$SYNC_HOST" ]]; then
  echo "ERROR: Set SYNC_HOST or WORKER_IP in .env (or pass SYNC=0 to skip sync)." >&2
  exit 1
fi

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: build-image.sh must run on an ARM64 DGX Spark (dgx-1), not $(uname -m)." >&2
  exit 1
fi

echo "[1/3] Preparing patched Mistral vLLM fork at $FORK_COMMIT..."
if [[ ! -d "$ENGINE_DIR/.git" ]]; then
  rm -rf "$ENGINE_DIR"
  git clone "$FORK_REPO" "$ENGINE_DIR"
fi
git -C "$ENGINE_DIR" checkout -q --detach "$FORK_COMMIT"
git -C "$ENGINE_DIR" reset -q --hard "$FORK_COMMIT"
git -C "$ENGINE_DIR" clean -qfd
git -C "$ENGINE_DIR" apply "$BUILD_DIR/patches/nemochonk-sm121.diff"
git -C "$ENGINE_DIR" apply "$BUILD_DIR/patches/gdp-adaptive-experts.diff"
git -C "$ENGINE_DIR" apply "$BUILD_DIR/patches/sparse-experts.diff"
git -C "$ENGINE_DIR" apply "$BUILD_DIR/patches/expert-overlap.diff"
git -C "$ENGINE_DIR" apply "$BUILD_DIR/patches/prompt-reading.diff"
git -C "$ENGINE_DIR" apply "$BUILD_DIR/patches/drafter-shortcut.diff"
git -C "$ENGINE_DIR" apply "$BUILD_DIR/patches/decode-router.diff"
git -C "$ENGINE_DIR" apply "$BUILD_DIR/patches/tp2-optimizations.diff"

echo "[2/3] Building $FINAL_TAG (~20-30 min on DGX Spark)..."
docker build ${BASE_IMAGE:+--build-arg BASE_IMAGE="$BASE_IMAGE"} \
  -t "$FINAL_TAG" -f "$BUILD_DIR/Dockerfile" "$BUILD_DIR"

if [[ "$SYNC" == "1" ]]; then
  echo "[3/3] Shipping $FINAL_TAG to $SYNC_HOST over ConnectX-7..."
  docker save "$FINAL_TAG" | gzip | ssh -o BatchMode=yes -o ConnectTimeout=10 "$SYNC_HOST" "gunzip | docker load"
  echo "Synced $FINAL_TAG to $SYNC_HOST."
else
  echo "[3/3] Skipping sync (SYNC=$SYNC)."
fi

echo "Done: $FINAL_TAG is ready."
