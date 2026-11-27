#!/usr/bin/env bash
# Controlled experiments of docs/paper_rev5/PROTOCOL_controlled.md.
#   bash docs/paper_rev5/scripts/run_controlled.sh serial  (all arms, one run at a time,
#        ordered so each seed completes the 2x2 before the next seed starts)
#   bash docs/paper_rev5/scripts/run_controlled.sh lane1 | lane2   (two lanes, needs ~6 GB free)
# Every run is resumable: re-running the same lane continues where it stopped.
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONUNBUFFERED=1
PY="/c/Users/Manan Mathur.000/glass-gpu-venv/Scripts/python.exe"
OUT=models/glass/exp_controlled
LOG=reports/glass/exp_controlled
mkdir -p "$OUT" "$LOG"

# One queue at a time, and one process per run. On 25 Nov 2026 a TaskStop left a queue's
# bash loop alive, a second queue was started, and five runs were trained twice at once.
QLOCK="$OUT/.queue.lock"
if ! mkdir "$QLOCK" 2>/dev/null; then echo "$(date) another queue holds $QLOCK; exiting"; exit 3; fi
echo $$ > "$QLOCK/pid"
trap 'rm -rf "$QLOCK"' EXIT

free_mb() { powershell -NoProfile -Command "[math]::Round((Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue)"; }
MIN_MB=${MIN_MB:-800}

run() {  # arm seed epochs flags...
  local arm=$1 seed=$2 ep=$3; shift 3
  local tag="ctl_${arm}_s${seed}"
  if ! mkdir "$OUT/$tag.lock" 2>/dev/null; then echo "$(date) $tag is locked; skipping"; return; fi
  # memory guard: this machine bugchecked twice under memory pressure (22 Nov 2026)
  while [ "$(free_mb | tr -d '\r')" -lt "$MIN_MB" ]; do echo "$(date) waiting for memory"; sleep 60; done
  echo "$(date) start $tag"
  "$PY" -m src.glass.train --seed "$seed" --epochs "$ep" --patience 999 --device cuda \
      --save-every-epoch --resume --out "$OUT/$tag.pt" "$@" >> "$LOG/$tag.log" 2>&1
  local rc=$?
  rm -rf "$OUT/$tag.lock"
  echo "$(date) end $tag (exit $rc)"
}

case "$1" in
  serial)
    for s in 1234 7 42; do
      run A    $s 40 --no-real-lenses --no-match --select sim
      run B    $s 40 --real-lenses    --match    --select real
      run AW   $s 40 --no-real-lenses --match    --select sim
      run BnoW $s 40 --real-lenses    --no-match --select real
    done
    for s in 1234 7 42; do run A20 $s 20 --no-real-lenses --no-match --select sim; done
    ;;
  calbank)
    # Bank whose source colours are calibrated on the training lenses (PROTOCOL amendment).
    [ -f data/glass/bank_cal_train/summary.json ] || \
      "$PY" -m src.glass.bank --workers 4 --out data/glass/bank_cal_train --source-gr-mean 0.196 \
        > "$LOG/bank_cal_train.log" 2>&1
    for s in 1234 7 42; do run A_cal $s 40 --no-real-lenses --no-match --select sim \
        --bank data/glass/bank_cal_train; done
    ;;
  lane1)
    for s in 1234 7 42; do run A  $s 40 --no-real-lenses --no-match --select sim; done
    for s in 1234 7 42; do run AW $s 40 --no-real-lenses --match    --select sim; done
    for s in 1234 7 42; do run A20 $s 20 --no-real-lenses --no-match --select sim; done
    ;;
  lane2)
    for s in 1234 7 42; do run B    $s 40 --real-lenses --match    --select real; done
    for s in 1234 7 42; do run BnoW $s 40 --real-lenses --no-match --select real; done
    ;;
  *) echo "usage: $0 lane1|lane2"; exit 2 ;;
esac
echo "$(date) $1 done"
