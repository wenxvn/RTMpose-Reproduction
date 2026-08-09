#!/usr/bin/env bash
set -u
echo "== RTMPose/MMPose checkpoints =="
find /data /datasets /mnt /workspace /share /home -xdev -type f \
  \( -iname '*rtmpose*.pth' -o -iname '*rtmdet*.pth' -o -iname '*cspnext*.pth' -o -iname '*.onnx' -o -iname '*.engine' \) \
  -print 2>/dev/null | head -300
echo "== dataset markers =="
find /data /datasets /mnt /workspace /share /home -xdev -type f \
  \( -name 'person_keypoints_train2017.json' -o -name 'person_keypoints_val2017.json' -o \
     -iname '*wholebody*.json' -o -iname '*aic*.json' \) \
  -print 2>/dev/null | head -300
