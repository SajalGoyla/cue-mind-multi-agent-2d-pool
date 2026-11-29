#!/usr/bin/env bash
# CueMind game-memory pilot (docs/PLAN_MEMORY_PILOT.md). Runs on the GCP VM as root, started by
# gcp/startup.sh on every boot; resumable (stage markers in $ROOT/state; games already played are
# kept). A 1-seed smoke check of both memory systems runs first. Progress: gs://<bucket>/progress.txt;
# final gs://<bucket>/STATUS (PILOT_DONE or FAILED:<stage>), then the VM shuts itself down. The VM
# disk is kept, so the main run can reuse the setup.
set -uo pipefail
B=${1:?usage: pipeline.sh <bucket>}
BRANCH=game-memory
ROOT=/opt/cm; REPO=$ROOT/repo; LOGS=$ROOT/logs; STATE=$ROOT/state
PYG=$REPO/.venv/bin/python; PYT=$ROOT/venv-train/bin/python; HF=$ROOT/hf/qwen2.5-3b-instruct
BASE=qwen2.5:3b-instruct
ARMS="pilot_mem_sa_base pilot_mem_sa_mem pilot_mem_ma_base pilot_mem_ma_mem"
export HOME=/root PATH="/root/.local/bin:/usr/local/bin:$PATH" PYTHONUNBUFFERED=1
mkdir -p $LOGS $STATE
exec 9>$ROOT/pipeline.lock
flock -n 9 || { echo "pipeline already running"; exit 0; }

up() { gcloud storage cp -q "$1" "gs://$B/$2" > /dev/null 2>&1 || true; }
progress() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/progress.txt; up $ROOT/progress.txt progress.txt; }

sync_out() {
  gcloud storage rsync -r -q $LOGS "gs://$B/out/logs" > /dev/null 2>&1
  for d in $REPO/results/pilot_*; do
    [ -d "$d" ] && gcloud storage rsync -r -q "$d" "gs://$B/out/results/$(basename $d)" > /dev/null 2>&1
  done
  [ -f $REPO/results/raw_logs_pilot_memory.zip ] && up $REPO/results/raw_logs_pilot_memory.zip out/results/raw_logs_pilot_memory.zip
  return 0
}

finish() {  # final status, upload everything, stop the VM (and the spot restart job, if any)
  echo "$1" > $ROOT/STATUS
  progress "STATUS $1"
  sync_out
  up $ROOT/STATUS STATUS
  gcloud scheduler jobs pause cuemind-restart --location us-central1 --quiet > /dev/null 2>&1 || true
  sleep 5
  shutdown -h now
  exit 0
}

run() {  # run <stage> <command...>: skip if done; on failure stop the whole pipeline
  local m=$1; shift
  [ -f $STATE/$m.done ] && return 0
  echo "$m" > $ROOT/current_stage
  progress "start $m"
  if "$@" >> $LOGS/$m.log 2>&1; then
    touch $STATE/$m.done
    progress "done $m"
    sync_out
  else
    local rc=$?
    progress "FAILED $m (exit $rc): $(tail -6 $LOGS/$m.log | tr '\n' ' ' | cut -c1-700)"
    finish "FAILED:$m"
  fi
}

heartbeat() {
  while true; do
    local s; s=$(cat $ROOT/current_stage 2>/dev/null)
    { date -u +%FT%TZ; echo "stage: $s"; tail -3 "$LOGS/$s.log" 2>/dev/null | cut -c1-300
      nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
      df -h / | tail -1; } > $ROOT/heartbeat.txt
    up $ROOT/heartbeat.txt heartbeat.txt
    sleep 300
  done
}

fetch_code() {
  for i in $(seq 1 30); do gcloud storage cp -q "gs://$B/code/cuemind.bundle" $ROOT/cuemind.bundle && break; sleep 10; done
  if [ ! -d $REPO/.git ]; then
    git clone -q -b $BRANCH $ROOT/cuemind.bundle $REPO
  else
    git -C $REPO fetch -q $ROOT/cuemind.bundle $BRANCH && git -C $REPO checkout -q -f FETCH_HEAD
  fi
  progress "boot; code $(git -C $REPO log -1 --format='%h %s')"
}

pilot_analysis() {
  cd $REPO && rm -f results/raw_logs_pilot_memory.zip \
    && zip -qr results/raw_logs_pilot_memory.zip $(for a in $ARMS; do echo results/$a/raw; done) \
    && .venv/bin/python experiments/analyze_memory_pilot.py
}

main() {
  fetch_code
  gcloud storage rm -q "gs://$B/STATUS" > /dev/null 2>&1 || true
  heartbeat &
  run setup bash $REPO/gcp/setup_vm.sh
  cd $REPO
  for a in pilot_mem_sa_mem pilot_mem_ma_mem; do  # smoke: one seed, both memory systems
    run smoke2-$a $PYG experiments/run_tournament.py --config experiments/configs/$a.yaml --seeds 1 \
        --out results/${a}_smoke2
    run smoke2-verify-$a $PYG gcp/check_games.py results/${a}_smoke2 2 0.05
  done
  for a in $ARMS; do
    run pilot-$a $PYG experiments/run_tournament.py --config experiments/configs/$a.yaml --out results/$a
    run pilot-verify-$a $PYG gcp/check_games.py results/$a 40 0.05
  done
  run pilot-analysis pilot_analysis
  finish PILOT_DONE
}

main
