#!/usr/bin/env bash
set -u
REPO="${1:-$PWD}"
DATA="$REPO/data/coco"
fail=0
check() {
  if [ "$1" -eq 0 ]; then printf 'OK      %s\n' "$2"; else printf 'MISSING %s\n' "$2"; fail=1; fi
}
echo "== repository =="
check "$(test -d "$REPO"; echo $?)" "$REPO"
git -C "$REPO" rev-parse HEAD 2>/dev/null || true
echo "== GPU =="
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv || { echo 'MISSING nvidia-smi'; fail=1; }
echo "== Python packages =="
if ! command -v python >/dev/null; then
  echo 'MISSING python'
  fail=1
elif ! python - <<'PY'
import importlib.util
import sys
required = ('torch', 'mmcv', 'mmengine', 'mmpose')
optional = ('mmdeploy', 'onnxruntime')
missing = []
for name in required + optional:
    spec = importlib.util.find_spec(name)
    state = 'OK' if spec else ('OPTIONAL_MISSING' if name in optional else 'MISSING')
    print(f'{name}: {state}')
    if not spec and name in required:
        missing.append(name)
try:
    import torch
    print('torch_version:', torch.__version__)
    print('torch_cuda:', torch.version.cuda)
    print('cuda_available:', torch.cuda.is_available())
    print('gpu_count:', torch.cuda.device_count())
    if not torch.cuda.is_available():
        missing.append('cuda')
except Exception as e:
    print('torch_error:', repr(e))
    missing.append('torch_import')
sys.exit(1 if missing else 0)
PY
then
  fail=1
fi
echo "== COCO link and contents =="
check "$(test -L "$DATA"; echo $?)" "$DATA is a symlink"
printf 'resolved: '; readlink -f "$DATA" 2>/dev/null || true
for item in \
  annotations/person_keypoints_train2017.json \
  annotations/person_keypoints_val2017.json \
  train2017 \
  val2017; do
  check "$(test -e "$DATA/$item"; echo $?)" "$DATA/$item"
done
echo "== COCO annotation and image counts =="
if ! python - "$DATA" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
expected = {'train2017': 118287, 'val2017': 5000}
ok = True
for split, expected_images in expected.items():
    ann = root / 'annotations' / f'person_keypoints_{split}.json'
    try:
        payload = json.loads(ann.read_text(encoding='utf-8'))
        json_images = len(payload.get('images', []))
        json_annotations = len(payload.get('annotations', []))
        disk_images = sum(1 for p in (root / split).iterdir() if p.is_file())
        print(f'{split}: json_images={json_images} annotations={json_annotations} disk_images={disk_images} expected_images={expected_images}')
        if json_images != expected_images or disk_images < expected_images:
            ok = False
    except Exception as exc:
        print(f'{split}: INVALID {exc!r}')
        ok = False
sys.exit(0 if ok else 1)
PY
then
  fail=1
fi
echo "== configs =="
mapfile -t configs < <(find "$REPO/configs" "$REPO/projects" -type f \( -iname '*rtmpose*py' -o -iname '*simcc*py' -o -iname '*rtmdet*py' \) 2>/dev/null | sort)
if [ "${#configs[@]}" -eq 0 ]; then
  echo 'MISSING RTMPose/SimCC config files'
  fail=1
else
  printf '%s\n' "${configs[@]:0:200}"
fi
echo "== checkpoints already present =="
find "$REPO" /home/zxw4090/zdc -xdev -type f \( -iname '*.pth' -o -iname '*.onnx' -o -iname '*.engine' \) -print 2>/dev/null | head -200
echo "== storage =="
df -h "$REPO" "$DATA" 2>/dev/null || true
if [ "$fail" -eq 0 ]; then echo 'PREFLIGHT_STATUS: READY_FOR_CONFIG_SELECTION'; else echo 'PREFLIGHT_STATUS: BLOCKED_ITEMS_ABOVE'; fi
exit "$fail"
