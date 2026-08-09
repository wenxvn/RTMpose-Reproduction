# RTMPose 复现工作流

这是本目录的唯一入口。开始新的对话或恢复中断的实验时，先读取本文件和 `repro_state.yaml`，再读取服务器上 MMPose 的实际配置，不要根据记忆猜配置名。

## 0. 当前快照

- 论文：`RTMPose 23.pdf`，arXiv:2303.07399v2（2023-07-03）。
- 现有代码：服务器截图显示位于 `/home/zxw4090/hanxiao/CiGPose/mmpose/`。
- 服务器：Ubuntu 20.04.6，3 张 RTX 4090，驱动 535.261.03，CUDA 12.2。
- 本地目录目前只有论文和 PPT，没有训练日志、数据集索引或 checkpoint。
- 因此第一阶段必须先确认 MMPose 版本、PyTorch/CUDA、数据集位置和可用 checkpoint。

## 1. 远程环境初始化

在服务器执行：

```bash
cd /home/zxw4090/hanxiao/CiGPose/mmpose
bash /path/to/this/workflow/scripts/check_rtmpose_server.sh
python - <<'PY'
import torch, mmcv, mmengine, mmpose
print('torch', torch.__version__, 'cuda', torch.version.cuda)
print('mmcv', mmcv.__version__, 'mmengine', mmengine.__version__)
print('mmpose', getattr(mmpose, '__version__', 'source tree'))
print('gpu_count', torch.cuda.device_count())
PY
find projects/rtmpose configs -iname '*rtmpose*' -o -iname '*simcc*' | sort | head -200
```

如果本目录脚本尚未传到服务器，可直接复制脚本内容，或先把本目录同步到服务器。不要先升级整个环境；先记录版本，避免破坏已有 CiGPose 环境。

## 2. 查找数据集和建立软链接

```bash
cd /home/zxw4090/hanxiao/CiGPose/mmpose
bash /path/to/this/workflow/scripts/find_rtmpose_datasets.sh
```

COCO 标准目录必须至少包含：

```text
coco/
  annotations/person_keypoints_train2017.json
  annotations/person_keypoints_val2017.json
  train2017/
  val2017/
```

找到真实目录后，用脚本建立链接（源目录必须是包含 `annotations/` 和图像目录的 COCO 根目录）：

```bash
bash /path/to/this/workflow/scripts/link_coco_dataset.sh \
  /真实路径/coco \
  /home/zxw4090/hanxiao/CiGPose/mmpose/data/coco
readlink -f data/coco
```

软链接不会复制数据，适合共享盘或 `/data`。如果 `data/coco` 已存在且不是链接，脚本会拒绝覆盖；先人工确认后再改名。AI Challenger、COCO-WholeBody、AP-10K、CrowdPose、MPII 也按同样原则链接，但不要把不同数据集混进同一个目录。

先查已有 checkpoint，避免重复下载：

```bash
bash /path/to/this/workflow/scripts/find_rtmpose_assets.sh
```

最低可运行组合是 COCO train/val + 一个 RTMPose pose checkpoint + 一个 detector checkpoint（若只测纯 pose，可使用 ground-truth boxes 或已有 bbox）。要复现论文最终额外数据结果，还需要 AI Challenger；要复现部署速度，还需要 MMDeploy、ONNX Runtime/TensorRT。下载前先用上面的搜索脚本确认共享目录中是否已有文件。

检查配置是否使用软链接目录：

```bash
grep -R "data_root\|person_keypoints_train2017" -n configs projects | grep -E 'coco|rtmpose' | head -80
```

## 3. 复现顺序

每个实验都必须记录：配置文件、代码版本（`git rev-parse HEAD`）、数据集路径、GPU 数量、seed、训练时长、最佳 checkpoint、验证 AP、显存和异常。建议使用 `experiments.csv` 记录一行一项实验。

| ID | 代码动作 | 论文位置 | 论文报告的效果/目标 | 解释 |
|---|---|---|---|---|
| E0 | 环境检查、列出 RTMPose 配置 | §4.1，表7（p7） | 环境可导入、GPU 可见 | 先排除环境问题，不产生模型结论 |
| E1 | 官方配置 + 官方 checkpoint 做单图/COCO val 推理 | §4.2，表4（p6） | COCO-only RTMPose-m + Faster R-CNN 约 73.6 AP；加入 AIC 后约 75.3 AP | 验证数据路径、预处理、权重和评估器 |
| E2 | trimmed SimCC + CSPNeXt-m，去掉 head 上采样 | §3.1、表1（p3） | 约 69.7 AP；SimCC* 约 71.3 AP | 证明一维坐标分类在低 FLOPs 下有效 |
| E3 | UDP heatmap 预训练 backbone | §3.2（p4） | 69.7 → 70.3 AP | 预训练改善特征初始化 |
| E4 | EMA、Flat-Cosine、norm/bias 不做 weight decay | §3.2（p4） | 70.3 → 70.4 → 70.7 AP | 分离记录每个策略的增益 |
| E5 | 180 epoch 强增强 + 30 epoch 弱增强 | §3.2（p4） | 纳入最终 RTMPose 训练设置 | 强阶段学姿态结构，弱阶段贴近真实分布 |
| E6 | 特征维度 256、加入 GAU | §3.3（p4） | 71.2 → 71.4；GAU 后约 71.9 AP | 增强关键点间全局依赖，代价较低 |
| E7 | soft-label 温度 τ=0.1、分离 σ、末端卷积 7×7 | §3.4、表2/3（p5） | 71.9 → 72.7 → 72.8 → 73.3 AP | 微设计消融，一次只改一个变量 |
| E8 | 270/420 epoch；COCO+AIC 平衡采样 | §3.4（p5）、表4/7（p6-7） | 270/420 epoch 为 73.5/73.7 AP；COCO+AIC 后约 75.3 AP | 训练时间和数据量带来的增益 |
| E9 | MMDeploy 导出；skip-frame、OKS NMS、OneEuro | §3.5、§4.3，表10-12（p5、p8-9） | RTMPose-m 256×192 CPU 约 11.06 ms、GPU 约 2.288 ms（表11） | 同时测精度、端到端延迟和稳定性 |

论文目标值是参考，不是保证值。MMPose 版本、检测器、flip test、batch size、随机种子、AIC 数据和评估脚本不同都会改变 AP；报告时必须同时给出“论文值”和“本次实测值”。

## 4. 运行模板

### E0 预检和权重

软链接完成后，先上传 `scripts/preflight_rtmpose.sh` 到服务器并运行：

```bash
bash scripts/preflight_rtmpose.sh /home/zxw4090/hanxiao/CiGPose/mmpose
```

只有看到 COCO 四项均为 `OK`、GPU 可见并列出 RTMPose 配置后，才进入 E1。先从输出中选定实际存在的 pose 配置名，再下载对应权重：

```bash
find configs projects -type f -iname '*rtmpose*.py' | sort
bash scripts/download_rtmpose_checkpoint.sh \
  rtmpose-m_8xb256-420e_coco-256x192 \
  checkpoints
```

上面的配置名是常见示例，必须以服务器 `find` 的结果和当前 MMPose 版本为准；下载脚本不会覆盖数据集，也不会自动猜 detector 权重。完整 pipeline 还需另外选择实际存在的 RTMDet 配置和权重。

如果预检显示 `mmcv` 或 `mmengine` 缺失，先不要训练或下载 checkpoint。先收集仓库版本和依赖约束：

```bash
cd /home/zxw4090/hanxiao/CiGPose/mmpose
git rev-parse HEAD
git status --short
python -m pip show torch mmpose mmcv mmengine
find requirements -maxdepth 2 -type f -print | sort
```

同时验证 CUDA 运行时确实能执行 kernel；`torch.cuda.is_available()` 单独为真还不够：

```bash
python - <<'PY'
import torch
x = torch.randn((1024, 1024), device='cuda')
y = x @ x
torch.cuda.synchronize()
print('cuda_kernel_ok', float(y.mean()))
PY
```

当前预检中 PyTorch 为 `2.10.0+cu128`，而服务器驱动报告 CUDA 12.2。若上述 kernel 报驱动或 CUDA 不兼容，应先按仓库要求调整 PyTorch/CUDA 环境，再安装匹配的 MMCV/MMEngine；不要直接安装最新版碰运气。

如果出现 `invalid device index`、`hasPrimaryContext` 或 CUDA kernel abort，不要继续安装 OpenMMLab 包到 `base` 环境。先检查 GPU 映射：

```bash
env | grep -E '^(CUDA|NVIDIA)'
nvidia-smi -L
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$i python -c "import torch; print('visible=$i count=', torch.cuda.device_count()); x=torch.ones(8, device='cuda'); torch.cuda.synchronize(); print('ok')"
done
```

当前服务器的 `base` 环境是 Python 3.13 + PyTorch 2.10/cu128，已经出现 `device_index=80` 崩溃；建议新建隔离环境（Python 3.10 或 3.11，PyTorch/CUDA 版本以仓库 requirements 和驱动兼容性为准），不要破坏 base 中的 vLLM/Ultralytics 等其他项目。

### 多 GPU 分配原则

同一个训练任务可以用 3 张 4090 做 DDP，命令示例：

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
torchrun --nproc_per_node=3 --master_port=29501 tools/train.py "$CONFIG" \
  --work-dir work_dirs/e2_ddp3 --launcher pytorch
```

这会加速单个实验，但不是严格 3 倍加速，通信、数据读取和验证都会产生开销；全局 batch size 也会变成“单卡 batch × 3”，学习率和显存需要重新确认。论文使用 8×A100，不能直接照搬其每卡 batch size。

当目标是同时比较多个消融实验时，通常更适合每张卡跑一个独立任务：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py "$CONFIG_E3" --work-dir work_dirs/e3_gpu0
CUDA_VISIBLE_DEVICES=1 python tools/train.py "$CONFIG_E4" --work-dir work_dirs/e4_gpu1
CUDA_VISIBLE_DEVICES=2 python tools/train.py "$CONFIG_E7" --work-dir work_dirs/e7_gpu2
```

结论：先用 3 卡 DDP 跑通并获得 E1/E2 基线；基线稳定后，将互相独立的 E3/E4/E7 分配到不同 GPU。每个任务必须使用独立 `work-dir`，避免日志和 checkpoint 覆盖。

先从仓库中找到与版本匹配的配置：

```bash
find configs projects -type f \( -iname '*rtmpose*py' -o -iname '*simcc*py' \) | sort
```

验证（把变量替换成实际文件）：

```bash
CONFIG=configs/body_2d_keypoint/rtmpose/coco-256x192/rtmpose-m_8xb256-420e_coco-256x192.py
CKPT=/path/to/checkpoint.pth
python tools/test.py "$CONFIG" "$CKPT" --work-dir work_dirs/e1_eval
```

训练：

```bash
GPUS=3
CUDA_VISIBLE_DEVICES=0,1,2 \
torchrun --nproc_per_node=$GPUS tools/train.py "$CONFIG" \
  --work-dir work_dirs/e2_baseline --launcher pytorch
```

如果仓库版本仍使用旧式启动器，则改用 `./tools/dist_train.sh "$CONFIG" 3`；以 `python tools/train.py -h` 的实际输出为准。不要把 8×A100 的论文 batch size 1024 直接照搬到 3×4090，先按单卡显存缩放 batch size，并按线性规则调整学习率，或者固定学习率做对照并明确说明。

单图冒烟测试：

```bash
python demo/image_demo.py \
  demo/demo.jpg "$CONFIG" "$CKPT" \
  --out-file work_dirs/smoke.jpg
```

## 5. 结果判定

### E1 官方资产映射

- Pose：`rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192-d8dd5ca4_20230127.pth`，匹配 `rtmpose-m_8xb256-420e_coco-256x192.py`。
- 轻量检测器：`rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth`，用于 RTMDet-nano + RTMPose-m pipeline。
- 高精度检测器：`rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth`，用于 RTMDet-m + RTMPose-m pipeline。
- 不要把 `aic-coco_pt-aic-coco` 联合数据配置、HumanArt、Body7、384×288 或其他模型尺寸的权重配给当前 COCO 256×192 配置。

每次实验完成后检查：

1. 日志中是否有 `coco/AP`、最佳 epoch 和验证集样本数。
2. 输入尺寸、flip test、检测器和 checkpoint 是否与论文表格一致。
3. AP 偏差超过约 1 个百分点时，先检查数据标注路径、MMPose commit、预训练权重和评估参数，再讨论算法差异。
4. 速度实验必须固定 batch=1，预热 50 次、正式 200 次，并分别报告纯 pose 和完整检测+pose pipeline；这对应论文 §4.3。

## 6. 跨对话恢复规则

新对话开始时执行以下命令并把输出贴入对话：

```bash
sed -n '1,280p' RTMPOSE_REPRO_WORKFLOW.md
cat repro_state.yaml
tail -50 experiments.csv 2>/dev/null || true
tail -100 server_actions.log 2>/dev/null || true
```

完成一个实验后更新 `repro_state.yaml` 的 `current_stage`、`experiments` 和 `notes`，并将命令、指标和错误追加到 `experiments.csv`。这样即使换了对话，也能恢复到最后一个已验证步骤，而不是从头猜测。

工作流文件本身是持久的，但它不会自动接收远程服务器上的终端操作。要保存命令和输出，请使用：

```bash
bash scripts/run_logged.sh python tools/test.py "$CONFIG" "$CKPT" \
  --work-dir work_dirs/e1_eval
```

软链接脚本会自动把源路径、目标路径和解析后的真实路径写入 `server_actions.log`。新对话能否知道某个软链接，取决于你是否把该日志或 `readlink -f` 输出同步/粘贴回本目录；没有证据时状态保持 `unknown`。
