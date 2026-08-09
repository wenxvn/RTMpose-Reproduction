#!/usr/bin/env bash
set -u
echo "== likely dataset roots =="
for root in /data /datasets /mnt /workspace /share /home; do
  [ -d "$root" ] || continue
  echo "-- $root --"
  find "$root" -xdev -type f \( \
    -name 'person_keypoints_train2017.json' -o \
    -name 'person_keypoints_val2017.json' -o \
    -name 'person_keypoints_val2017.json.zip' -o \
    -iname '*wholebody*' -o -iname '*aic*' -o -iname '*ap-10k*' -o \
    -iname '*crowdpose*' -o -iname '*mpii*' \
  \) -print 2>/dev/null | head -300
done
echo "== COCO roots with both annotation files =="
for ann in $(find /data /datasets /mnt /workspace /share /home -xdev -type f -name 'person_keypoints_train2017.json' 2>/dev/null | head -100); do
  base="$(dirname "$(dirname "$ann")")"
  if [ -f "$base/annotations/person_keypoints_val2017.json" ]; then
    printf '%s\n' "$base"
  fi
done
