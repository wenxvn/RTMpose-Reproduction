#!/usr/bin/env bash
set -Eeuo pipefail

REPO="${1:-/home/zxw4090/hanxiao/CiGPose/mmpose}"
cd "$REPO"

echo '== RTMPose E4-E7 static audit =='
echo "repo: $REPO"
echo -n 'git_commit: '
git rev-parse HEAD 2>/dev/null || echo 'unavailable (not a git checkout)'
echo 'training_started: no'

echo
echo '== candidate configuration files =='
find configs projects -type f \( \
  -iname '*rtmpose*.py' -o \
  -iname '*simcc*.py' -o \
  -iname '*coco*.py' \
\) | sort | grep -E 'rtmpose|simcc' | head -200 || true

echo
echo '== E4-E7 implementation keywords =='
rg -n --glob '*.py' \
  'EMAHook|CosineAnnealing|FlatCosine|paramwise_cfg|norm_decay_mult|bias_decay_mult|RandomBBoxTransform|Albumentation|MixUp|SimCCLabel|simcc_split_ratio|sigma|gau_cfg|final_layer_kernel_size|input_size|feature_dim|hidden_dims' \
  configs projects mmpose 2>/dev/null | head -400 || true

echo
echo '== loaded configuration summaries =='
python - <<'PY'
from pathlib import Path
from pprint import pprint
from mmengine.config import Config

paths = [
    Path('configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192.py'),
    Path('configs/body_2d_keypoint/simcc/coco/simcc_mobilenetv2_wo-deconv-8xb64-210e_coco-256x192.py'),
]
paths += sorted(Path('configs').glob('**/*rtmpose*.py'))[:30]
paths += sorted(Path('configs').glob('**/*simcc*.py'))[:30]

seen = set()
for path in paths:
    path = path.as_posix()
    if path in seen or not Path(path).is_file():
        continue
    seen.add(path)
    print(f'\n===== {path} =====')
    try:
        cfg = Config.fromfile(path)
    except Exception as exc:
        print('LOAD_ERROR:', repr(exc))
        continue

    model = cfg.get('model', {})
    backbone = model.get('backbone', {})
    head = model.get('head', {})
    print('model_type:', model.get('type'))
    print('backbone_type:', backbone.get('type'))
    print('backbone_channels:', {k: backbone.get(k) for k in (
        'arch', 'deepen_factor', 'widen_factor', 'out_indices',
        'out_channels', 'init_cfg') if k in backbone})
    print('head_type:', head.get('type'))
    print('head_fields:', {k: head.get(k) for k in (
        'in_channels', 'out_channels', 'input_size',
        'in_featuremap_size', 'simcc_split_ratio',
        'final_layer_kernel_size', 'gau_cfg', 'decoder',
        'loss') if k in head})
    print('train_cfg:', dict(cfg.get('train_cfg', {})))
    print('optimizer:', dict(cfg.get('optim_wrapper', {})))
    print('param_scheduler:')
    pprint([dict(x) for x in cfg.get('param_scheduler', [])])
    print('custom_hooks:')
    pprint([dict(x) for x in cfg.get('custom_hooks', [])])
    pipeline = cfg.get('train_pipeline', [])
    print('train_pipeline:', [x.get('type') for x in pipeline])
    print('randomness:', cfg.get('randomness'))

print('\n===== implementation source locations =====')
try:
    import inspect
    from mmpose.models.heads import RTMCCHead, SimCCHead
    print('RTMCCHead:', inspect.getsourcefile(RTMCCHead))
    print('SimCCHead:', inspect.getsourcefile(SimCCHead))
except Exception as exc:
    print('SOURCE_IMPORT_ERROR:', repr(exc))
PY

echo
echo 'AUDIT_STATUS: COMPLETE_NO_TRAINING'
