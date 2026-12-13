#!/usr/bin/env bash
# Model-size runs with Qwen2.5-32B (docs/plans/PLAN_SCALE_32B.md). Runs on the GCP VM as root, started
# by gcp/startup.sh on every boot; resumable (stage markers in $ROOT/state; games already played
# are kept). Order = priority: smoke checks, shot-test tool vs Stat, condition A vs Rule.
# Condition B vs Stat runs only if gs://<bucket>/enable_v3b exists (checked when it is reached).
# Robustness: a failed stage is retried 3 times (games are resumable; Ollama is restarted between
# tries); a spot preemption is handled by the Cloud Scheduler restart job.
# Progress: gs://<bucket>/progress.txt and heartbeat.txt; final gs://<bucket>/STATUS
# (SCALE_DONE, BUDGET_STOP or FAILED:<stage>), then the VM shuts itself down.
# Alerts: status changes go to Cloud Logging (log "cuemind-alerts") and a heartbeat entry every
# 5 min (log "cuemind-heartbeat"); alert policies email on both (gcp/alerts_scale.sh).
# Budget: the heartbeat counts the VM's running minutes across boots; past CAP_HOURS the
# pipeline uploads what it has and stops the VM for good.
set -uo pipefail
B=${1:?usage: pipeline_scale.sh <bucket>}
BRANCH=main
MODEL=qwen2.5:32b-instruct
CAP_HOURS=140   # spot g2-standard-8 ~$0.35/h (on-demand ~$0.85/h) + disk/NAT; user cap ~$150
ROOT=/opt/cm; REPO=$ROOT/repo; LOGS=$ROOT/logs; STATE=$ROOT/state
PYG=$REPO/.venv/bin/python
EXPS="s32_shot_test s32_v3a"
PARALLEL=3   # games at once = Ollama parallel slots (falls back to 2 if 3 do not fit on the GPU)
export HOME=/root PATH="/root/.local/bin:/usr/local/bin:$PATH" PYTHONUNBUFFERED=1
mkdir -p $LOGS $STATE
exec 9>$ROOT/pipeline.lock
flock -n 9 || { echo "pipeline already running"; exit 0; }

up() { gcloud storage cp -q "$1" "gs://$B/$2" > /dev/null 2>&1 || true; }
progress() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/progress.txt; up $ROOT/progress.txt progress.txt; }
alert() {  # alert <severity> <message>: a Cloud Logging entry that the email alert policy matches
  gcloud logging write cuemind-alerts "$2" --severity="$1" > /dev/null 2>&1 || true
}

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
  case $1 in
    SCALE_DONE) alert NOTICE "CueMind 32B: all runs done; VM stopping" ;;
    *) alert ERROR "CueMind 32B: pipeline stopped with $1; VM stopping" ;;
  esac
  sync_out
  up $ROOT/STATUS STATUS
  gcloud scheduler jobs pause cuemind-restart --location us-central1 --quiet > /dev/null 2>&1 || true
  sleep 5
  shutdown -h now
  exit 0
}

run() {  # run <stage> <command...>: skip if done; retry up to 3 times, then stop the pipeline
  local m=$1; shift
  [ -f $STATE/$m.done ] && return 0
  echo "$m" > $ROOT/current_stage
  local try rc=0
  for try in 1 2 3; do
    progress "start $m (try $try)"
    if "$@" >> $LOGS/$m.log 2>&1; then
      touch $STATE/$m.done
      progress "done $m"
      [[ $m == main-* ]] && alert NOTICE "CueMind 32B: finished $m"
      sync_out
      return 0
    fi
    rc=$?
    progress "try $try of $m failed (exit $rc): $(tail -4 $LOGS/$m.log | tr '\n' ' ' | cut -c1-500)"
    alert WARNING "CueMind 32B: $m failed on try $try (exit $rc); retrying"
    systemctl restart ollama; sleep 60
  done
  progress "FAILED $m after 3 tries"
  finish "FAILED:$m"
}

configure_ollama() {  # every boot: N parallel slots; check the model still sits fully on the GPU
  local n=$1
  mkdir -p /etc/systemd/system/ollama.service.d
  printf '[Service]\nEnvironment="OLLAMA_NUM_PARALLEL=%s"\nEnvironment="OLLAMA_MAX_LOADED_MODELS=1"\nEnvironment="OLLAMA_KEEP_ALIVE=24h"\nEnvironment="OLLAMA_FLASH_ATTENTION=1"\nEnvironment="OLLAMA_KV_CACHE_TYPE=q8_0"\n' "$n" \
    > /etc/systemd/system/ollama.service.d/override.conf
  systemctl daemon-reload && systemctl restart ollama && sleep 8
  curl -s http://localhost:11434/api/generate \
    -d "{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"options\":{\"num_ctx\":8192},\"stream\":false}" > /dev/null
  ollama ps | grep -q "100% GPU"
}

heartbeat() {  # every 5 min: status upload, results sync, heartbeat log entry, running-time budget
  while true; do
    local s mins; s=$(cat $ROOT/current_stage 2>/dev/null)
    mins=$(( $(cat $ROOT/minutes 2>/dev/null || echo 0) + 5 )); echo $mins > $ROOT/minutes
    { date -u +%FT%TZ; echo "stage: $s; VM running time $((mins / 60)) h $((mins % 60)) min (cap ${CAP_HOURS} h)"
      tail -2 "$LOGS/$s.log" 2>/dev/null | cut -c1-300
      ollama ps 2>/dev/null | tail -1
      nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
      df -h / | tail -1; } > $ROOT/heartbeat.txt
    up $ROOT/heartbeat.txt heartbeat.txt
    gcloud logging write cuemind-heartbeat "stage $s, $mins min" --severity=INFO > /dev/null 2>&1 || true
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
  if configure_ollama $PARALLEL; then
    progress "ollama: $PARALLEL parallel slots, model fully on the GPU"
  else
    PARALLEL=2
    configure_ollama 2 || { progress "model does not fit on the GPU"; finish FAILED:gpu; }
    progress "ollama: 3 slots did not fit on the GPU; using 2"
  fi
  alert NOTICE "CueMind 32B: VM booted; $PARALLEL games in parallel"
  # smoke: one seed of each experiment (2 systems x 2 seats), timing in the log
  for e in $EXPS; do
    run smoke-$e $PYG experiments/run_tournament.py --config experiments/configs/$e.yaml --seeds 1 \
        --out results/${e}_smoke --workers $PARALLEL
    run smoke-verify-$e $PYG gcp/check_games.py results/${e}_smoke 4 0.05
  done
  for e in $EXPS; do
    run main-$e $PYG experiments/run_tournament.py --config experiments/configs/$e.yaml --out results/$e \
        --workers $PARALLEL
    run verify-$e $PYG gcp/check_games.py results/$e 240 0.05
  done
  if gcloud storage ls "gs://$B/enable_v3b" > /dev/null 2>&1; then  # optional third experiment
    e=s32_v3b
    run smoke-$e $PYG experiments/run_tournament.py --config experiments/configs/$e.yaml --seeds 1 \
        --out results/${e}_smoke --workers $PARALLEL
    run main-$e $PYG experiments/run_tournament.py --config experiments/configs/$e.yaml --out results/$e \
        --workers $PARALLEL
    run verify-$e $PYG gcp/check_games.py results/$e 240 0.05
  fi
  finish SCALE_DONE
}

main
