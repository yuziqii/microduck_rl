#!/usr/bin/env bash
# One-click Feetech HD-1910 Route A training & monitoring helper.
#
# Usage:
#   ./scripts/train_hd1910.sh all                     # Stage 1 -> Stage 2 -> Stage 3
#   ./scripts/train_hd1910.sh walk|stand|velstand     # Run a single stage from scratch
#   ./scripts/train_hd1910.sh resume <stage> [ckpt]   # Resume one stage to target iters
#   ./scripts/train_hd1910.sh resume-all <stage> [ckpt] # Resume stage then finish remaining stages
#   ./scripts/train_hd1910.sh bg <cmd> [args...]      # Run any of the above detached in background
#   ./scripts/train_hd1910.sh tb                      # Start TensorBoard on port ${TB_PORT:-6006}
#   ./scripts/train_hd1910.sh status                  # Show GPU, running job, latest checkpoints
#   ./scripts/train_hd1910.sh eval <stage> [ckpt]     # CPU-export & run quantitative eval
#   ./scripts/train_hd1910.sh stop                    # Stop background training started via `bg`
#
# Tunable env vars:
#   NUM_ENVS=4096  WALK_ITERS=5000  STAND_ITERS=3000  VELSTAND_ITERS=6000
#   SAVE_INTERVAL=250  TB_PORT=6006  WALK_CKPT=/path/to.pt  STAND_CKPT=/path/to.pt

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

NUM_ENVS="${NUM_ENVS:-4096}"
WALK_ITERS="${WALK_ITERS:-5000}"
STAND_ITERS="${STAND_ITERS:-3000}"
VELSTAND_ITERS="${VELSTAND_ITERS:-6000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-250}"
TB_PORT="${TB_PORT:-6006}"

LOG_DIR="$ROOT_DIR/logs/hd1910_runs"
OUT_DIR="$ROOT_DIR/out/hd1910"
PID_FILE="$LOG_DIR/train.pid"

TASK_WALK="Mjlab-Velocity-Flat-Backlash-MicroDuck-HD1910"
TASK_STAND="Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910"
TASK_VELSTAND="Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910"

EXP_WALK="velocity_hd1910"
EXP_STAND="standup_hd1910"
EXP_VELSTAND="velstand_hd1910"

mkdir -p "$LOG_DIR" "$OUT_DIR"

# Find the newest run dir under logs/rsl_rl/<exp> that has checkpoints, and its highest model_N.pt.
latest_ckpt() {
  local exp="$1"
  local exp_dir="$ROOT_DIR/logs/rsl_rl/$exp"
  [[ -d "$exp_dir" ]] || return 1
  local run_dir ckpt
  while IFS= read -r run_dir; do
    [[ -n "$run_dir" ]] || continue
    ckpt="$(find "$run_dir" -maxdepth 1 -name 'model_*.pt' \
      | awk -F'model_|\\.pt' '{print $2, $0}' | sort -n | tail -n 1 | cut -d' ' -f2-)"
    if [[ -n "$ckpt" ]]; then
      echo "$ckpt"
      return 0
    fi
  done < <(find "$exp_dir" -mindepth 1 -maxdepth 1 -type d | sort -r)
  return 1
}

stage_meta() {
  case "$1" in
    walk)     echo "$TASK_WALK|$EXP_WALK|$WALK_ITERS|walk" ;;
    stand)    echo "$TASK_STAND|$EXP_STAND|$STAND_ITERS|getup" ;;
    velstand) echo "$TASK_VELSTAND|$EXP_VELSTAND|$VELSTAND_ITERS|all" ;;
    *) echo "Unknown stage: $1 (expected: walk | stand | velstand)" >&2; exit 1 ;;
  esac
}

run_eval_stage() {
  local stage="$1"
  local ckpt="${2:-}"
  IFS='|' read -r task exp _ eval_mode <<< "$(stage_meta "$stage")"

  if [[ -z "$ckpt" ]]; then
    ckpt="$(latest_ckpt "$exp")" || {
      echo "[error] No checkpoint found under logs/rsl_rl/$exp" >&2
      exit 1
    }
  fi

  local onnx="$OUT_DIR/${stage}.onnx"
  echo "=== [Export] $stage: $ckpt -> $onnx ==="
  uv run --frozen scripts/export.py "$task" \
    --checkpoint-file "$ckpt" \
    --onnx-file "$onnx" \
    --num-envs 1 \
    --device cpu

  echo "=== [Eval] $stage ($eval_mode) ==="
  uv run --frozen scripts/eval_hd1910.py "$onnx" --mode "$eval_mode" --trials 5 || true
}

run_train_stage() {
  local stage="$1"
  local resume_ckpt="${2:-}"
  IFS='|' read -r task exp target_iters _ <<< "$(stage_meta "$stage")"

  if ! uv run --frozen python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "[error] CUDA is unavailable (common after laptop suspend/resume)." >&2
    echo "        Try: sudo modprobe -r nvidia_uvm && sudo modprobe nvidia_uvm" >&2
    exit 1
  fi

  local iters="$target_iters"
  local resume_args=()
  if [[ -n "$resume_ckpt" ]]; then
    if [[ "$resume_ckpt" == "auto" ]]; then
      resume_ckpt="$(latest_ckpt "$exp")" || {
        echo "[error] No checkpoint found to resume under logs/rsl_rl/$exp" >&2
        exit 1
      }
    fi
    [[ -f "$resume_ckpt" ]] || { echo "[error] Checkpoint not found: $resume_ckpt" >&2; exit 1; }
    local ckpt_name run_dir cur_iter
    ckpt_name="$(basename "$resume_ckpt")"
    run_dir="$(basename "$(dirname "$resume_ckpt")")"
    if [[ "$ckpt_name" =~ ^model_([0-9]+)\.pt$ ]]; then
      cur_iter="${BASH_REMATCH[1]}"
    else
      echo "[error] Cannot parse iteration number from $ckpt_name" >&2
      exit 1
    fi
    iters=$(( target_iters - cur_iter ))
    if (( iters <= 0 )); then
      echo "[error] $ckpt_name (iter $cur_iter) already reached target $target_iters. Set higher *_ITERS to train further." >&2
      exit 1
    fi
    resume_args=(
      --agent.resume True
      --agent.load-run "$run_dir"
      --agent.load-checkpoint "$ckpt_name"
    )
  fi

  local ts
  ts="$(date +%Y%m%d_%H%M%S)"
  local logfile="$LOG_DIR/${stage}_${ts}.log"

  echo "============================================================"
  echo "[Train] stage=$stage  task=$task"
  if [[ -n "$resume_ckpt" ]]; then
    echo "        resume=$resume_ckpt (remaining_iters=$iters -> target=$target_iters)"
  else
    echo "        max_iterations=$iters"
  fi
  echo "        num_envs=$NUM_ENVS  save_interval=$SAVE_INTERVAL"
  echo "        log=$logfile"
  echo "============================================================"

  local env_args=()
  if [[ "$stage" == "velstand" ]]; then
    local w_ckpt="${WALK_CKPT:-$(latest_ckpt "$EXP_WALK" || true)}"
    local s_ckpt="${STAND_CKPT:-$(latest_ckpt "$EXP_STAND" || true)}"
    if [[ -z "$w_ckpt" || -z "$s_ckpt" ]]; then
      echo "[error] Stage 3 needs both walk & stand teacher checkpoints." >&2
      echo "        Found WALK_CKPT='${w_ckpt}' STAND_CKPT='${s_ckpt}'" >&2
      echo "        Run walk & stand first, or set WALK_CKPT / STAND_CKPT." >&2
      exit 1
    fi
    echo "        HD1910_WALK_CKPT=$w_ckpt"
    echo "        HD1910_STAND_CKPT=$s_ckpt"
    env_args+=(HD1910_WALK_CKPT="$w_ckpt" HD1910_STAND_CKPT="$s_ckpt")
  fi

  env "${env_args[@]}" uv run --frozen train "$task" \
    --env.scene.num-envs "$NUM_ENVS" \
    --agent.max-iterations "$iters" \
    --agent.save-interval "$SAVE_INTERVAL" \
    --agent.logger tensorboard \
    "${resume_args[@]}" \
    2>&1 | tee "$logfile"

  local ckpt
  ckpt="$(latest_ckpt "$exp")"
  echo "[Done] $stage latest checkpoint: $ckpt"
  run_eval_stage "$stage" "$ckpt"
}

run_resume_all() {
  local stage="${1:-walk}"
  local ckpt="${2:-auto}"
  case "$stage" in
    walk)
      run_train_stage walk "$ckpt"
      run_train_stage stand
      run_train_stage velstand
      ;;
    stand)
      run_train_stage stand "$ckpt"
      run_train_stage velstand
      ;;
    velstand)
      run_train_stage velstand "$ckpt"
      ;;
    *) echo "Unknown stage: $stage (expected: walk | stand | velstand)" >&2; exit 1 ;;
  esac
}

cmd_bg() {
  local target="${1:-all}"
  case "$target" in
    all|walk|stand|velstand|resume|resume-all) ;;
    *) echo "Usage: $0 bg <all|walk|stand|velstand|resume|resume-all> [args...]" >&2; exit 1 ;;
  esac

  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "[warn] Training already running (PID $(cat "$PID_FILE")). Run '$0 status' or '$0 stop'."
    exit 1
  fi

  local ts
  ts="$(date +%Y%m%d_%H%M%S)"
  local bg_log="$LOG_DIR/bg_${target}_${ts}.log"
  setsid "$0" "$@" > "$bg_log" 2>&1 < /dev/null &
  local pid=$!
  echo "$pid" > "$PID_FILE"
  echo "[Started] background '$*' (PID=$pid)"
  echo "  Follow log:  tail -f $bg_log"
  echo "  Status:      $0 status"
  echo "  TensorBoard: $0 tb"
  echo "  Stop:        $0 stop"
}

cmd_stop() {
  if [[ ! -f "$PID_FILE" ]]; then
    echo "No PID file found at $PID_FILE."
    exit 0
  fi
  local pid
  pid="$(cat "$PID_FILE")"
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    echo "Sent SIGTERM to process group -$pid."
  else
    echo "Process $pid is not running."
  fi
  rm -f "$PID_FILE"
}

cmd_status() {
  echo "=== Running Job ==="
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    local pid
    pid="$(cat "$PID_FILE")"
    echo "Active background training PID=$pid"
    ps -o pid,etime,pcpu,pmem,cmd --ppid "$pid" -p "$pid" 2>/dev/null || true
  else
    echo "No background job tracked by $PID_FILE."
  fi

  echo ""
  echo "=== GPU ==="
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
      --format=csv,noheader
  else
    echo "nvidia-smi not available"
  fi

  echo ""
  echo "=== Latest Checkpoints ==="
  for stage in walk stand velstand; do
    IFS='|' read -r _ exp _ _ <<< "$(stage_meta "$stage")"
    local c
    c="$(latest_ckpt "$exp" 2>/dev/null || true)"
    printf "  %-10s %s\n" "$stage:" "${c:-<none>}"
  done

  echo ""
  echo "=== Recent Log Tail ==="
  local last_log
  last_log="$(find "$LOG_DIR" -maxdepth 1 -name '*.log' | sort | tail -n 1)"
  if [[ -n "$last_log" ]]; then
    echo "File: $last_log"
    tail -n 15 "$last_log"
  else
    echo "<no logs yet>"
  fi
}

cmd_tb() {
  echo "Starting TensorBoard on http://localhost:${TB_PORT} (logdir: $ROOT_DIR/logs/rsl_rl)"
  exec uv run --frozen tensorboard --logdir "$ROOT_DIR/logs/rsl_rl" --host 0.0.0.0 --port "$TB_PORT"
}

usage() {
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  all)
    run_train_stage walk
    run_train_stage stand
    run_train_stage velstand
    ;;
  walk|stand|velstand)
    run_train_stage "$cmd"
    ;;
  resume)
    run_train_stage "${1:-walk}" "${2:-auto}"
    ;;
  resume-all)
    run_resume_all "${1:-walk}" "${2:-auto}"
    ;;
  bg)       cmd_bg "$@" ;;
  stop)     cmd_stop ;;
  status)   cmd_status ;;
  tb)       cmd_tb ;;
  eval)     run_eval_stage "${1:-velstand}" "${2:-}" ;;
  -h|--help|help) usage ;;
  *) echo "Unknown command: $cmd" >&2; usage; exit 1 ;;
esac
