# RTMPose 官方 checkpoint baseline 恢复提示词

请继续当前工作区的 RTMPose 复现实验。开始前必须完整读取：

- `AGENTS.md`
- `RTMPOSE_REPRO_WORKFLOW.md`
- `repro_state.yaml`
- `experiments.csv`
- `server_actions.log`

当前工作区：`D:\\wenxvn(2)\\姿态估计\\AAA\\8.6RTMpose复现`

远程 MMPose 源码树：`/home/zxw4090/hanxiao/CiGPose/mmpose`

当前目标是先用作者提供的官方 RTMPose checkpoint 建立 baseline，不从头训练 E2/E3，也不要启动 E6a、E6b 或其他训练实验。

GPU 规则：

- GPU1 始终禁止使用。
- 只允许在确认新的服务器输出后使用 GPU0；GPU2 也必须先核验所有者和进程。
- 记录中的 GPU、PID、训练进度都是最后已知状态，不能当作当前状态。启动前先运行 `nvidia-smi`，并检查 GPU0/GPU2 的进程命令行和所有者。
- 由于根分区曾出现 `/tmp` 空间不足，评测前优先使用 `/home/zxw4090/tmp_rtmpose` 作为 `TMPDIR`。

当前已验证的官方 pose 资产：

- 配置：`configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192.py`
- 权重：`checkpoints/official/rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192-d8dd5ca4_20230127.pth`
- 权重 SHA256：`929f00f2d84764aa0297decf13a84556642e43cbf5fca8cfb16e7326d92dfd97`
- 数据集：`/home/zxw4090/zdc/data/coco`
- 环境：conda `rtmpose310`，PyTorch `2.1.2+cu121`，MMPose `1.3.2`

论文对应关系：

- 这项官方 checkpoint 评测属于工作流 E1，对应论文 §4.2、表4的 COCO 主结果验证。
- 论文表4中的约 `73.6 AP` 使用 COCO-only 和 Faster R-CNN 检测框；COCO+AIC 约 `75.3 AP` 不能用 GT boxes 或 RTMDet 结果代替。
- 当前最先执行的是 GT-box pose-only baseline，用于验证配置、权重、数据和评估器；结果不能直接宣称为严格的表4 Faster R-CNN 结果。
- 已有历史 E1 GT-box 结果为 `AP=0.758873`、`flip_test=false`，仅供对照，新的服务器输出必须重新核验后才能继续。

第一步只读资源核验，不要直接启动训练或评测：

```bash
cd /home/zxw4090/hanxiao/CiGPose/mmpose
conda activate rtmpose310
set +e
nvidia-smi
ps -eo pid,etimes,args | grep -E 'tools/test.py|tools/train.py|llama-server|dfine|deudf' | grep -v grep
df -h /tmp /home
```

确认 GPU0 没有冲突任务后，运行官方 RTMPose-m GT-box baseline：

```bash
cd /home/zxw4090/hanxiao/CiGPose/mmpose
conda activate rtmpose310
mkdir -p /home/zxw4090/tmp_rtmpose
export CUDA_VISIBLE_DEVICES=0
export TMPDIR=/home/zxw4090/tmp_rtmpose
mkdir -p work_dirs/e1_official_m_gpu0_gtbox

CONFIG=configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192.py
CKPT=checkpoints/official/rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192-d8dd5ca4_20230127.pth

python tools/test.py "$CONFIG" "$CKPT" \
  --work-dir work_dirs/e1_official_m_gpu0_gtbox \
  --cfg-options \
  model.test_cfg.flip_test=False \
  val_dataloader.dataset.bbox_file=None \
  test_dataloader.dataset.bbox_file=None \
  2>&1 | tee work_dirs/e1_official_m_gpu0_gtbox/eval.log
```

评测结束后必须核验并记录：

```bash
grep -E 'coco/AP|coco/AP50|coco/AP75|coco/AR|Traceback|CUDA out of memory|OutOfMemory' \
  work_dirs/e1_official_m_gpu0_gtbox/eval.log | tail -n 30
sha256sum "$CKPT"
nvidia-smi
```

然后更新 `repro_state.yaml`、`experiments.csv` 和 `server_actions.log`。每个结果必须记录配置、checkpoint、SHA256、MMPose git commit、数据集根目录、检测框来源、输入尺寸、flip-test、GPU、seed、AP、延迟和错误。不要把 GT-box 结果写成 Faster R-CNN 表4结果。

如果要继续评测表4中的其他模型，先逐个核验 t/s/l 的官方 checkpoint、配置、输入尺寸和 SHA256；当前状态只确认了 m 权重，不能用 `coco_m_256.pth`、`coco_l_256.pth` 等未核验文件冒充官方权重。GPU1 仍然禁止使用。
