#!/usr/bin/env bash
set -u
REPO="${1:-$PWD}"
echo "[repo] $REPO"
test -d "$REPO" || { echo "ERROR: repo not found"; exit 1; }
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv || echo "WARN: nvidia-smi unavailable"
python - <<'PY'
import importlib.util
mods = ['torch', 'mmcv', 'mmengine', 'mmpose']
for name in mods:
    spec = importlib.util.find_spec(name)
    print(f'{name}: {spec.origin if spec else "MISSING"}')
try:
    import torch
    print('torch_version:', torch.__version__)
    print('torch_cuda:', torch.version.cuda)
    print('cuda_available:', torch.cuda.is_available())
    print('gpu_count:', torch.cuda.device_count())
except Exception as e:
    print('torch_check_error:', repr(e))
PY
echo "[rtmpose configs]"
find "$REPO/configs" "$REPO/projects" -type f \( -iname '*rtmpose*py' -o -iname '*simcc*py' \) 2>/dev/null | sort | head -200
echo "[git]"
git -C "$REPO" rev-parse HEAD 2>/dev/null || true
git -C "$REPO" status --short 2>/dev/null || true
