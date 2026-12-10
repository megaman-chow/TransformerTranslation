#!/usr/bin/env bash
# BTC A/B + ablation experiment queue (blueprint section 13).
#
# Runs each variant sequentially on the single GPU. Each training run is
# resumable (checkpoints_btc*/latest.pt) — if the script or machine dies,
# just re-run it; completed configs are skipped via a done-marker file.
#
# Order follows the blueprint: primary A/B comparison first, then the
# ablation/null matrix, then walk-forward evaluation of the winner.
#
# Usage:  bash experiments/run_btc_queue.sh
#         bash experiments/run_btc_queue.sh --from b1   # resume at a step

set -u
cd "$(dirname "$0")/.."

# Single-instance lock: a stale lock from a crashed run is detected via the
# recorded PID and reclaimed; a live lock makes this a no-op.
LOCK_DIR=cache/queue.lock
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  old_pid=$(cat "$LOCK_DIR/pid" 2>/dev/null || echo "")
  if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
    echo "queue already running (pid $old_pid); exiting"
    exit 0
  fi
  rm -rf "$LOCK_DIR"
  mkdir "$LOCK_DIR"
fi
echo $$ > "$LOCK_DIR/pid"
trap 'rm -rf "$LOCK_DIR"' EXIT

PY=venv/Scripts/python.exe
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DONE_DIR=cache/queue_done
mkdir -p "$DONE_DIR"

FROM="${2:-a0}"
step_reached=0

run_train() {  # $1=config module, $2=label
  local cfg="$1" label="$2"
  if [ "$step_reached" -eq 0 ]; then
    [ "$label" = "$FROM" ] && step_reached=1 || return 0
  fi
  [ -f "$DONE_DIR/$label" ] && { echo "== $label already done, skipping"; return 0; }
  echo "===== TRAIN $label ($cfg) ====="
  BTC_CONFIG="$cfg" "$PY" train_btc.py || { echo "!! $label failed"; return 1; }
  touch "$DONE_DIR/$label"
}

# IMPORTANT: launch only after any running train_btc.py has finished — two
# trainers on the same checkpoint dir would corrupt each other's state.
# Re-running is safe: train_btc.py auto-resumes from latest.pt, and finished
# configs are skipped via markers in cache/queue_done/.

run_train config_btc    a0
run_train config_btc_b  b1   # Model B: real oscillation features

# Primary paired comparison (blueprint section 12): pinball loss primary,
# block-bootstrap CIs, M0 baselines.
echo "===== EVAL A0 vs B1 ====="
"$PY" experiments/eval_btc_ab.py \
  --ckpt-a checkpoints_btc/best.pt \
  --ckpt-b checkpoints_btc_b/best.pt \
  --mode-a none --mode-b real || echo "!! eval failed"

# Ablations + nulls (section 13). Run regardless of B1 outcome — the nulls
# calibrate the false-positive rate of the whole pipeline.
run_train config_btc_n1 n1   # N1: shuffled oscillation (timing destroyed)
run_train config_btc_n2 n2   # N2: surrogate oscillation (phase-randomized)
run_train config_btc_b2 b2   # B2: phase-only oscillation stats
run_train config_btc_b3 b3   # B3: scalar-only oscillation stats
run_train config_btc_b5 b5   # B5: quality-gate stats only

echo "===== QUEUE COMPLETE ====="
echo "Next: pick the winner, then run experiments/walk_forward_btc.py"
