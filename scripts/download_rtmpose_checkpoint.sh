#!/usr/bin/env bash
set -euo pipefail
CONFIG_NAME="${1:?usage: download_rtmpose_checkpoint.sh CONFIG_NAME [DEST_DIR]}"
DEST="${2:-checkpoints}"
mkdir -p "$DEST"
command -v mim >/dev/null || { echo 'ERROR: openmim is not installed; install it in the existing environment first.'; exit 1; }
echo "Downloading config: $CONFIG_NAME"
echo "Destination: $(readlink -f "$DEST")"
mim download mmpose --config "$CONFIG_NAME" --dest "$DEST"
echo 'Download command completed. Verify the resulting .pth file before evaluation.'
