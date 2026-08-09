#!/usr/bin/env bash
set -euo pipefail
SRC="${1:?usage: link_coco_dataset.sh /real/coco/root /mmpose/data/coco}"
DST="${2:?usage: link_coco_dataset.sh /real/coco/root /mmpose/data/coco}"
[ -d "$SRC" ] || { echo "ERROR: source is not a directory: $SRC"; exit 1; }
[ -f "$SRC/annotations/person_keypoints_train2017.json" ] || { echo "ERROR: missing train annotation"; exit 1; }
[ -f "$SRC/annotations/person_keypoints_val2017.json" ] || { echo "ERROR: missing val annotation"; exit 1; }
if [ -e "$DST" ] && [ ! -L "$DST" ]; then
  echo "ERROR: destination exists and is not a symlink: $DST"
  echo "Inspect it before moving or replacing it."
  exit 1
fi
mkdir -p "$(dirname "$DST")"
ln -sfn "$(readlink -f "$SRC")" "$DST"
RESOLVED="$(readlink -f "$DST")"
echo "linked: $DST -> $RESOLVED"
du -sh "$DST" 2>/dev/null || true
LOG_FILE="${RTMPOSE_ACTION_LOG:-server_actions.log}"
printf '[%s] SYMLINK src=%s dst=%s resolved=%s\n' "$(date -Is)" "$(readlink -f "$SRC")" "$DST" "$RESOLVED" >> "$LOG_FILE"
