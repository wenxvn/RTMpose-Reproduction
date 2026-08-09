#!/usr/bin/env bash
set -o pipefail
LOG_FILE="${RTMPOSE_ACTION_LOG:-server_actions.log}"
mkdir -p "$(dirname "$LOG_FILE")" 2>/dev/null || true
printf '\n[%s] CMD:' "$(date -Is)" | tee -a "$LOG_FILE"
printf ' %q' "$@" | tee -a "$LOG_FILE"
printf '\n' | tee -a "$LOG_FILE"
"$@" 2>&1 | tee -a "$LOG_FILE"
status=${PIPESTATUS[0]}
printf '[%s] EXIT: %s\n' "$(date -Is)" "$status" | tee -a "$LOG_FILE"
exit "$status"
