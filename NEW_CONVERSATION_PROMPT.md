# RTMPose Table 4 PicoDet-s reproduction handoff

Continue the RTMPose paper Table 4 reproduction in this workspace:

`D:\wenxvn(2)\姿态估计\AAA\8.6RTMpose复现`

Before answering or producing server commands, fully read:

- `AGENTS.md`
- `RTMPOSE_REPRO_WORKFLOW.md`
- `repro_state.yaml`
- the tail of `experiments.csv`
- the tail of `server_actions.log`

The remote MMPose tree is:

`/home/zxw4090/hanxiao/CiGPose/mmpose`

The immediate objective is to reproduce the paper Table 4 group:

| Detector and pose model | Paper AP |
|---|---:|
| PicoDet-s 320 + AIC RTMPose-t | 0.643 |
| PicoDet-s 320 + AIC RTMPose-s | 0.688 |
| PicoDet-s 320 + AIC RTMPose-m | 0.732 |
| PicoDet-s 320 + AIC RTMPose-l | 0.742 |

Protocol: PaddleDetection PicoDet-s, detector input 320x320, pose input 256x192, AIC(220K)+COCO RTMPose checkpoints, `flip_test=false`, and physical GPU1 only.

## Hard constraints

- Physical GPU1 is the only authorized GPU. GPU0 and GPU2 are prohibited and occupied by external D-FINE jobs.
- Run a fresh `nvidia-smi` and process audit immediately before every GPU action.
- Do not modify the working `rtmpose310` environment.
- Do not repair, delete or reuse the old broken Conda environment `/home/zxw4090/anaconda3/envs/PaddleDetection`.
- Continue the isolated environment `/home/zxw4090/anaconda3/envs/picodet26_repro_20260809`; do not recreate it.
- Do not copy or symlink CUDA/cuDNN libraries from other environments.
- Use a TMPDIR under `/home/zxw4090/hanxiao/CiGPose`, because the root filesystem has previously been nearly full.
- Put risky work inside a child `bash <<'BASH' ... BASH`; do not leave `set -euo pipefail` active in the interactive SSH shell.
- Preserve exact configs, commits, hashes, dataset root, detector protocol, GPU, return codes, errors, AP and timing. Keep paper targets separate from measured results.

## Verified current state

New environment:

`/home/zxw4090/anaconda3/envs/picodet26_repro_20260809`

Installed and verified:

- Python 3.8.20
- NumPy 1.23.5
- protobuf 3.20.3
- Paddle GPU 2.6.2 official CUDA 11.8 wheel
- `paddle.is_compiled_with_cuda() == True`
- Paddle build CUDA = 11.8
- Paddle build cuDNN = 8.6.0

The physical-GPU1 Paddle tiny kernel failed before any detector work because `libcudnn.so` could not be loaded. The read-only audit completed at 2026-08-09 16:38:18 and established:

- The target environment contains no Conda or pip cuDNN package.
- `ldconfig` exposes cuBLAS but no `libcudnn`.
- Inherited `LD_LIBRARY_PATH` contains unrelated `dms-lws-fusion` and system CUDA paths and is not a reproducible solution.
- Other environments/package caches contain cuDNN 8.7, 8.9.7 and 9.x libraries. Do not copy or link them into the target environment.
- Audit log: `work_dirs/table4_picodet_s_cudnn_audit_run1.log`.
- `/home/zxw4090/hanxiao/CiGPose/PaddleDetection_release_2_6` is absent.
- `/home/zxw4090/hanxiao/CiGPose/picodet_assets/picodet_s_320_coco_lcnet.pdparams` is absent.

Last verified GPU snapshot at 2026-08-09 16:23:53:

- GPU0: 19476 MiB, prohibited, D-FINE plus shared services.
- GPU1: 8302 MiB, 0%, shared Qwen/BGE only.
- GPU2: 19522 MiB, prohibited, D-FINE plus shared services.

Historical GPU state is not authorization to launch; recheck it.

## Immediate next action

First provide one complete, copy-pasteable child-Bash command that:

1. Activates `picodet26_repro_20260809` without changing other environments.
2. Uses the dedicated `/home` TMPDIR and disables user-site packages.
3. Installs an environment-local CUDA 11 cuDNN matching Paddle's 8.6.0 build, preferably `nvidia-cudnn-cu11==8.6.0.163` and its matching dependency. Do not install cuDNN 9.x.
4. Discovers the installed `nvidia/cudnn/lib` and `nvidia/cublas/lib` directories programmatically.
5. Builds a clean `LD_LIBRARY_PATH` with those environment-local directories first, excluding inherited foreign-environment cuDNN paths.
6. Audits package versions and actual resolved libraries.
7. Rechecks GPU1 memory/process ownership and refuses to run if unexpected compute jobs or excessive memory are present.
8. Runs only the tiny Paddle matrix kernel with `CUDA_VISIBLE_DEVICES=1` and requires `PADDLE_GPU1_KERNEL_OK`.
9. Returns safely to the interactive SSH shell and writes a new log under MMPose `work_dirs`.

Do not clone PaddleDetection or download weights in the same command unless the kernel gate succeeds and all checks are explicit. A conservative two-stage command is acceptable and preferred.

After the kernel succeeds, continue in this order:

1. Clone PaddleDetection `release/2.6` into `/home/zxw4090/hanxiao/CiGPose/PaddleDetection_release_2_6` and record the exact commit.
2. Install release/2.6 dependencies only in the new environment and verify `ppdet` imports.
3. Verify config `configs/picodet/picodet_s_320_coco_lcnet.yml` and record SHA256.
4. Download the official weight from `https://paddledet.bj.bcebos.com/models/picodet_s_320_coco_lcnet.pdparams` and record bytes/SHA256.
5. Evaluate PicoDet-s on all 5000 COCO val images. Keep detector bbox AP separate from pose AP; official detector bbox AP target is about 0.291.
6. Export and audit persistent all-class and person-only bbox JSON files, including schema, category IDs, image IDs, record counts and SHA256.
7. Only after the detector audit, sequentially evaluate AIC RTMPose-t/s/m/l on physical GPU1 with pose input 256x192 and `flip_test=false`.
8. Produce a consolidated table containing measured AP, paper AP, error in AP points, return codes and final COCO metric lines.

Do not invent server results. When the user supplies terminal output, verify it, map it to the workflow stage, and update `repro_state.yaml`, `experiments.csv`, and `server_actions.log` before continuing.
