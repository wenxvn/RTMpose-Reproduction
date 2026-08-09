# RTMPose reproduction instructions

Before answering or changing this project, read `RTMPOSE_REPRO_WORKFLOW.md` and `repro_state.yaml`.

This repository is a reproduction notebook, not the MMPose source tree. The source tree is on the remote server at the path recorded in `repro_state.yaml`. Do not invent local training results. When the user provides a server command output, map it to the workflow stage and update the state file only after the result is verified.

For every experiment, preserve the exact config, MMPose git commit, dataset root, checkpoint, detector, input size, flip-test setting, GPU count, seed, metric, latency and errors. Keep paper targets separate from measured values. Never replace a real dataset directory with a symlink without checking it first.

