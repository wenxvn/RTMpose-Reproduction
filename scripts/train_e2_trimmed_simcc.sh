#!/usr/bin/env bash
set -Eeuo pipefail

# E2: trimmed SimCC + CSPNeXt-m baseline.
# The architecture must already be encoded by CONFIG on the server. This
# launcher only runs it and records the exact inputs used for the experiment.

REPO="${REPO:-/home/zxw4090/hanxiao/CiGPose/mmpose}"
CONFIG_ARG="${1:-}"
WORK_DIR="${2:-$REPO/work_dirs/e2_trimmed_simcc}"
GPU_IDS="${GPU_IDS:-0,1,2}"
GPUS="${GPUS:-$(awk -F, '{print NF}' <<<"$GPU_IDS")}"
SEED="${SEED:-3407}"
EPOCHS="${EPOCHS:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
DATA_ROOT="${DATA_ROOT:-$REPO/data/coco}"
PRETRAIN="${PRETRAIN:-}"

die() {
  echo "ERROR: $*" >&2
  exit 2
}

[[ -n "$CONFIG_ARG" ]] || die "usage: $0 CONFIG [WORK_DIR]"
[[ -d "$REPO" ]] || die "REPO does not exist: $REPO"

if [[ "$CONFIG_ARG" = /* ]]; then
  CONFIG="$CONFIG_ARG"
else
  CONFIG="$REPO/$CONFIG_ARG"
fi

[[ -f "$CONFIG" ]] || die "config does not exist: $CONFIG"
if [[ -n "$PRETRAIN" ]]; then
  [[ -f "$PRETRAIN" ]] || die "pretrain does not exist: $PRETRAIN"
fi
[[ -f "$DATA_ROOT/annotations/person_keypoints_train2017.json" ]] || die "COCO train annotations missing under $DATA_ROOT"
[[ -f "$DATA_ROOT/annotations/person_keypoints_val2017.json" ]] || die "COCO val annotations missing under $DATA_ROOT"
[[ -d "$DATA_ROOT/train2017" ]] || die "COCO train images missing under $DATA_ROOT"
[[ -d "$DATA_ROOT/val2017" ]] || die "COCO val images missing under $DATA_ROOT"

mkdir -p "$WORK_DIR"
cp "$CONFIG" "$WORK_DIR/config_used.py"
if git -C "$REPO" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git -C "$REPO" rev-parse HEAD > "$WORK_DIR/git_commit.txt"
  git -C "$REPO" status --short > "$WORK_DIR/git_status.txt"
else
  printf 'unavailable: source directory is not a Git work tree\n' > "$WORK_DIR/git_commit.txt"
  : > "$WORK_DIR/git_status.txt"
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$WORK_DIR/gpu_inventory.csv"

{
  printf 'experiment=E2\n'
  printf 'config=%s\n' "$CONFIG"
  printf 'pretrain=%s\n' "${PRETRAIN:-config_defined_or_none}"
  printf 'dataset_root=%s\n' "$DATA_ROOT"
  printf 'gpu_ids=%s\n' "$GPU_IDS"
  printf 'gpu_count=%s\n' "$GPUS"
  printf 'seed=%s\n' "$SEED"
  printf 'epochs=%s\n' "${EPOCHS:-config_default}"
  printf 'per_gpu_batch_size=%s\n' "${BATCH_SIZE:-config_default}"
  printf 'input_size=must_match_config\n'
  printf 'flip_test=must_match_config; set false for E1-comparable evaluation\n'
} > "$WORK_DIR/experiment_metadata.txt"

export CUDA_VISIBLE_DEVICES="$GPU_IDS"

CFG_OPTS=("randomness.seed=$SEED")
if [[ -n "$EPOCHS" ]]; then
  CFG_OPTS+=("train_cfg.max_epochs=$EPOCHS")
fi
if [[ -n "$BATCH_SIZE" ]]; then
  CFG_OPTS+=("train_dataloader.batch_size=$BATCH_SIZE")
fi

CMD=(torchrun --standalone --nproc_per_node="$GPUS" tools/train.py "$CONFIG"
  --work-dir "$WORK_DIR" --launcher pytorch --cfg-options "${CFG_OPTS[@]}")

printf 'command=' > "$WORK_DIR/command.txt"
printf '%q ' "${CMD[@]}" >> "$WORK_DIR/command.txt"
printf '\n' >> "$WORK_DIR/command.txt"
printf 'Starting E2 on CUDA_VISIBLE_DEVICES=%s (%s processes)\n' "$GPU_IDS" "$GPUS"
"${CMD[@]}" 2>&1 | tee "$WORK_DIR/train.log"
