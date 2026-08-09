#!/usr/bin/env bash
set -Eeuo pipefail

REPO="${REPO:-/home/zxw4090/hanxiao/CiGPose/mmpose}"
cd "$REPO"

echo '== E2 candidate files =='
find configs projects -type f \( \
  -iname '*simcc*wo-deconv*.py' -o \
  -iname '*rtmpose-m*coco*256x192.py' \
\) | sort

echo '== Existing CSPNeXt-m checkpoint =='
if [[ -f checkpoints/pretrained/cspnext-m_pretrained.pth ]]; then
  ls -lh checkpoints/pretrained/cspnext-m_pretrained.pth
  sha256sum checkpoints/pretrained/cspnext-m_pretrained.pth
else
  echo 'MISSING checkpoints/pretrained/cspnext-m_pretrained.pth'
fi

python - <<'PY'
from pprint import pprint
from mmengine.config import Config

paths = [
    'configs/body_2d_keypoint/simcc/coco/'
    'simcc_mobilenetv2_wo-deconv-8xb64-210e_coco-256x192.py',
    'configs/body_2d_keypoint/rtmpose/coco/'
    'rtmpose-m_8xb256-420e_coco-256x192.py',
    'projects/rtmpose/rtmpose/body_2d_keypoint/'
    'rtmpose-m_8xb256-420e_coco-256x192.py',
]

for path in paths:
    print(f'\n===== {path} =====')
    try:
        cfg = Config.fromfile(path)
    except Exception as exc:
        print('LOAD_ERROR:', repr(exc))
        continue

    print('train_batch_size:', cfg.train_dataloader.get('batch_size'))
    print('val_batch_size:', cfg.val_dataloader.get('batch_size'))
    print('train_cfg:')
    pprint(dict(cfg.train_cfg))
    print('randomness:', cfg.get('randomness'))
    print('auto_scale_lr:', cfg.get('auto_scale_lr'))
    print('backbone:')
    pprint(dict(cfg.model.backbone))
    print('head:')
    pprint(dict(cfg.model.head))
    print('codec:')
    pprint(dict(cfg.codec) if cfg.get('codec') else None)
    print('optim_wrapper:')
    pprint(dict(cfg.optim_wrapper))
    print('param_scheduler:')
    pprint([dict(item) for item in cfg.param_scheduler])
    print('custom_hooks:')
    pprint([dict(item) for item in cfg.get('custom_hooks', [])])
    print('train_pipeline_types:')
    pprint([item.get('type') for item in cfg.train_pipeline])
PY
