#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
export PYTHONPATH="$repo_root/learning${PYTHONPATH:+:$PYTHONPATH}"
export SCI1_RUN22_DIR="${SCI1_RUN22_DIR:-$HOME/sci1_runs/b2w_run}"
python_bin="${SCI1_PYTHON:-python3}"
logs="$SCI1_RUN22_DIR/logs"

mkdir -p "$logs"
for stage in aux grid; do
    printf '%s start v135_%s\n' "$(date '+%m-%d %T')" "$stage" >> "$logs/progress"
    if "$python_bin" -u -m sci1.v135_pools "$stage" > "$logs/v135_$stage.log" 2>&1; then
        printf '%s done v135_%s (exit 0)\n' "$(date '+%m-%d %T')" "$stage" >> "$logs/progress"
    else
        status=$?
        printf '%s done v135_%s (exit %s)\n' "$(date '+%m-%d %T')" "$stage" "$status" >> "$logs/progress"
        printf 'v135_%s failed. See %s\n' "$stage" "$logs/v135_$stage.log" >&2
        exit "$status"
    fi
done
printf '%s RUN22 DONE\n' "$(date '+%m-%d %T')" >> "$logs/progress"
