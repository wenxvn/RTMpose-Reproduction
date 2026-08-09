# RTMPose 论文表4复现恢复提示词

请继续当前工作区的 RTMPose 论文表4复现。开始前必须完整读取：

- `AGENTS.md`
- `RTMPOSE_REPRO_WORKFLOW.md`
- `repro_state.yaml`
- `experiments.csv`
- `server_actions.log`

本地工作区：`D:\\wenxvn(2)\\姿态估计\\AAA\\8.6RTMpose复现`

远程 MMPose 源码树：`/home/zxw4090/hanxiao/CiGPose/mmpose`

环境：conda `rtmpose310`，PyTorch `2.1.2+cu121`，MMCV `2.1.0`，MMEngine `0.10.7`，MMDetection `3.2.0`，MMPose `1.3.2`。远程源码目录没有 `.git`，因此 git commit 记为 `unavailable_no_git_repository`。

## 任务边界

- 只复现论文 §4.2 表4的官方 checkpoint 推理结果。
- 不从头训练，不恢复 E3，不启动 E6 或其他训练。
- 物理 GPU0、GPU1、GPU2 均已获得用户授权，但历史 GPU 状态不能当作当前状态。每次启动前必须重新运行 `nvidia-smi`，并核验完整进程命令行和所有者。
- 远程没有 `rg`，使用 `grep`。
- 交互 shell 保持 `set +e`，不要遗留 `set -euo pipefail`。
- 使用 `/home/zxw4090/tmp_rtmpose` 作为 `TMPDIR`，避免根分区 `/tmp` 空间问题。
- 不覆盖已有 work-dir；失败重试必须使用新目录。
- 每个结果必须保存配置、checkpoint、SHA256、数据集根目录、检测框来源、输入尺寸、flip-test、GPU、AP、延迟、返回码和错误。

## 已完成的论文表4结果

### COCO-only + Faster R-CNN，256×192，flip_test=false

| 模型 | 论文 AP | 实测 AP |
|---|---:|---:|
| RTMPose-t | 0.658 | 0.665936 |
| RTMPose-s | 0.696 | 0.705443 |
| RTMPose-m | 0.736 | 0.739868 |
| RTMPose-l | 0.748 | 0.753920 |

### AIC(220K) + Faster R-CNN，256×192，flip_test=false

| 模型 | 论文 AP | 实测 AP |
|---|---:|---:|
| RTMPose-t | 0.671 | 0.671516 |
| RTMPose-s | 0.711 | 0.711175 |
| RTMPose-m | 0.753 | 0.752860 |
| RTMPose-l | 0.763 | 0.762604 |

### AIC(220K) + RTMDet-nano 320×320，Pose 256×192，flip_test=false

| 模型 | 论文 AP | 实测 AP |
|---|---:|---:|
| RTMPose-t | 0.644 | 0.643251 |
| RTMPose-s | 0.685 | 0.685048 |
| RTMPose-m | 0.732 | 0.731522 |
| RTMPose-l | 0.742 | 0.741281 |

RTMDet-nano 检测器 bbox AP=0.4030；这是官方仓库 README 的检测器质量指标，不是论文表4单独列出的 AP。

### AIC(220K) + RTMDet-m 640×640，Pose 256×192，flip_test=false

| 模型 | 论文 AP | 实测 AP | 状态 |
|---|---:|---:|---|
| RTMPose-m | 0.757 | 0.757145 | 完成，2853/2853，TEST/TEE/WAIT RC=0 |
| RTMPose-l | 0.766 | 0.765587 | 完成，2853/2853，TEST/TEE/WAIT RC=0 |

RTMDet-m 检测器结果：bbox AP=0.6250，AP50=0.8440，AP75=0.6820。检测框 JSON：

```text
work_dirs/table4_rtmdet_m_coco_val_gpu0/rtmdet_m_coco_val.bbox.json
SHA256=8eb2675a66b40bf8b754f232b4680e288f0bd00c321826b42c8e9e23bd02bafd
records=182533
unique image IDs=4999
category IDs=[1]
```

RTMDet-m pose 正式成功 work-dir：

```text
work_dirs/table4_rtmdet_m_rtmpose_m_gpu1_retry2
work_dirs/table4_rtmdet_m_rtmpose_l_gpu2_retry2
```

前两次失败只属于路径覆盖错误，没有 AP：第一次产生 `coco/coco/annotations`，第二次继承了 `detection/coco/val2017`。正式 retry2 已通过同时覆盖 `data_root`、`ann_file` 和 `data_prefix.img` 修正。

## 新对话第一步：完成 RTMDet-m 组最终只读审计

不要重跑模型。先让用户在服务器执行并粘贴输出：

```bash
cd /home/zxw4090/hanxiao/CiGPose/mmpose
conda activate rtmpose310
set +e

M_WORK=work_dirs/table4_rtmdet_m_rtmpose_m_gpu1_retry2
L_WORK=work_dirs/table4_rtmdet_m_rtmpose_l_gpu2_retry2

grep -E 'Epoch\(test\).*coco/AP:' "$M_WORK/eval.log" "$L_WORK/eval.log"

grep -nE 'Traceback \(most recent call last\)|CUDA out of memory|OutOfMemoryError|FileNotFoundError|AssertionError|RuntimeError:' \
  "$M_WORK/eval.log" "$L_WORK/eval.log" || true

sha256sum \
  checkpoints/official/rtmpose-m_simcc-aic-coco_pt-aic-coco_420e-256x192-63eb25f7_20230126.pth \
  checkpoints/official/rtmpose-l_simcc-aic-coco_pt-aic-coco_420e-256x192-f016ffe0_20230126.pth \
  work_dirs/table4_rtmdet_m_coco_val_gpu0/rtmdet_m_coco_val.bbox.json

nvidia-smi
ps -eo user,pid,ppid,etimes,args | \
  grep -E 'tools/(test|train)\.py|llama-server|dfine|deudf' | grep -v grep
```

核验无真实错误、SHA256 和 GPU 退出状态后，更新 `repro_state.yaml`、`experiments.csv`、`server_actions.log`，把 RTMDet-m 组标记为 fully audited。

## 接下来复现：YOLOv3 + COCO-only RTMPose-t/s/m/l

论文位置：§4.2，表4。协议：

- Detector：YOLOv3
- Detector input：608×608
- Pose input：256×192
- Extra Data：无，使用 COCO-only RTMPose checkpoint 家族
- flip test：不使用
- 论文目标 AP：RTMPose-t `0.660`、s `0.703`、m `0.747`、l `0.757`

对应已验证的 COCO-only pose checkpoint：

```text
t: checkpoints/official/rtmpose-tiny_simcc-coco_pt-aic-coco_420e-256x192-e613ba3f_20230127.pth
   SHA256=77ffc7e802acf10951c353e8bc68b4f05218121177ceaea163aa124436ba6fb7
s: checkpoints/official/rtmpose-s_simcc-coco_pt-aic-coco_420e-256x192-8edcf0d7_20230127.pth
   SHA256=29dcacbb5c5f3ab2f03a67fedcb58cf7287f93b9a8a9d893f42416b63fc304ba
m: checkpoints/official/rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192-d8dd5ca4_20230127.pth
   SHA256=929f00f2d84764aa0297decf13a84556642e43cbf5fca8cfb16e7326d92dfd97
l: checkpoints/official/rtmpose-l_simcc-coco_pt-aic-coco_420e-256x192-1352a4d2_20230127.pth
   SHA256=bdacdf0fd7026877d9c4d8823b510057e4e3922271f93041f44322cd03fe094d
```

### YOLOv3 第一阶段只做资产和协议核验

YOLOv3 608×608 的精确 detector config、checkpoint、SHA256 和导出协议尚未验证。不要直接用现有 `320` 配置冒充论文的 `608×608`，也不要直接启动 GPU。先执行只读搜索：

```bash
cd /home/zxw4090/hanxiao/CiGPose/mmpose
conda activate rtmpose310
set +e

find configs demo projects -type f -iname '*yolov3*.py' 2>/dev/null | sort
find checkpoints -type f \( -iname '*yolov3*.pth' -o -iname '*darknet*.pth' \) 2>/dev/null | sort

grep -R -nE 'YOLOv3|yolov3|608.?608|608,' \
  projects/rtmpose demo configs 2>/dev/null | head -250

python - <<'PY'
import mmdet
from pathlib import Path

root = Path(mmdet.__file__).resolve().parent
print('MMDET_PACKAGE=', root)
for p in sorted(root.parent.rglob('*yolov3*.py')):
    print(p)
PY
```

根据实际输出确认：

1. 配置确实使用 detector input 608×608，而不是 320×320。
2. detector checkpoint 与配置匹配，并记录文件大小和 SHA256。
3. test_cfg 的 score threshold、NMS IoU、max_per_img。
4. COCO val2017 数据根目录和 `instances_val2017.json`。
5. 是否可通过 `test_evaluator.outfile_prefix` 同时计算 detector bbox AP 并导出持久 JSON。
6. 官方仓库/模型索引中该 detector 的来源和指标，检测器 AP 与论文最终 keypoint AP 分开记录。

资产和协议核验完成后，才制定 GPU0 生成 YOLOv3 bbox JSON、核验 SHA256/schema/image IDs，再在 GPU0/1/2 分配 RTMPose-t/s/m/l 的正式命令。每次 GPU 启动前都必须使用新的 `nvidia-smi` 和进程命令行核验。

YOLOv3 之后尚未完成的表4组是 PicoDet-s 320×320 + AIC(220K) RTMPose-t/s/m/l，论文目标 `0.643/0.688/0.732/0.742`。该组涉及 PaddleDetection，放在 YOLOv3 之后处理。
