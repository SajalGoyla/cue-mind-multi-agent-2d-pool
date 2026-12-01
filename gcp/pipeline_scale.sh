#!/usr/bin/env bash
# Model-size runs with Qwen2.5-32B (docs/PLAN_SCALE_32B.md). Runs on the GCP VM as root, started
# by gcp/startup.sh on every boot; resumable (stage markers in $ROOT/state; games already played
# are kept). Order = priority: smoke check, shot-test tool vs Stat, condition A vs Rule, then
# condition B vs Stat if the runtime cap allows.
# Progress: gs://<bucket>/progress.txt and heartbeat.txt; final gs://<bucket>/STATUS
# (SCALE_DONE, BUDGET_STOP or FAILED:<stage>), then the VM shuts itself down.
# Budget: the heartbeat counts the VM's running minutes across boots; past CAP_HOURS the
# pipeline uploads what it has and stops the VM for good.
set -uo pipefail
B=${1:?usage: pipeline_scale.sh <bucket>}
BRANCH=stat-plus
MODEL=qwen2.5:32b-instruct
CAP_HOURS=140   # g2-standard-8 on-demand ~$0.85/h + disk/NAT: ~$130 at the cap (user cap: ~$150)
ROOT=/opt/cm; REPO=$ROOT/repo; LOGS=$ROOT/logs; STATE=$ROOT/state
PYG=$REPO/.venv/bin/python
EXPS="s32_shot_test s32_v3a s32_v3b"
export HOME=/root PATH="/root/.local/bin:/usr/local/bin:$PATH" PYTHONUNBUFFERED=1
mkdir -p $LOGS $STATE
exec 9>$ROOT/pipeline.lock
flock -n 9 || { echo "pipeline already running"; exit 0; }

up() { gcloud storage cp -q "$1" "gs://$B/$2" > /dev/null 2>&1 || true; }
progress() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/progress.txt; up $ROOT/progress.txt progress.txt; }

sync_out() {
  gcloud storage rsync -r -q $LOGS "gs://$B/out/logs" > /dev/null 2>&1
  for d in $REPO/results/s32_*; do
    [ -d "$d" ] && gcloud storage rsync -r -q "$d" "gs://$B/out/results/$(basename $d)" > /dev/null 2>&1
  done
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

heartbeat() {  # every 5 min: status upload, results sync, running-time budget
  while true; do
    local s mins; s=$(cat $ROOT/current_stage 2>/dev/null)
    mins=$(( $(cat $ROOT/minutes 2>/dev/null || echo 0) + 5 )); echo $mins > $ROOT/minutes
    { date -u +%FT%TZ; echo "stage: $s; VM running time $((mins / 60)) h $((mins % 60)) min (cap ${CAP_HOURS} h)"
      tail -2 "$LOGS/$s.log" 2>/dev/null | cut -c1-300
      ollama ps 2>/dev/null | tail -1
      nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
      df -h / | tail -1; } > $ROOT/heartbeat.txt
    up $ROOT/heartbeat.txt heartbeat.txt
    sync_out
    if [ $mins -ge $((CAP_HOURS * 60)) ]; then
      touch $ROOT/budget_stop
      pkill -f run_tournament.py
      finish BUDGET_STOP
    fi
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

main() {
  [ -f $ROOT/budget_stop ] && { progress "budget cap already reached; not running"; finish BUDGET_STOP; }
  fetch_code
  gcloud storage rm -q "gs://$B/STATUS" > /dev/null 2>&1 || true
  heartbeat &
  run setup bash $REPO/gcp/setup_vm_scale.sh $MODEL
  cd $REPO
  export CUEMIND_LLM_CACHE=$ROOT/llm_cache.sqlite
  # smoke: one seed of each experiment (2 systems x 2 seats), timing in the log
  for e in $EXPS; do
    run smoke-$e $PYG experiments/run_tournament.py --config experiments/configs/$e.yaml --seeds 1 \
        --out results/${e}_smoke
    run smoke-verify-$e $PYG gcp/check_games.py results/${e}_smoke 4 0.05
  done
  for e in $EXPS; do
    run main-$e $PYG experiments/run_tournament.py --config experiments/configs/$e.yaml --out results/$e
    run verify-$e $PYG gcp/check_games.py results/$e 240 0.05
  done
  finish SCALE_DONE
}

main
