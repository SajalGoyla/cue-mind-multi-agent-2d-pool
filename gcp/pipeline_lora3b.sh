#!/usr/bin/env bash
# HISTORICAL: ran the v2 LoRA run (docs/RESULTS_LORA_3B.md) at commit 60115fc as gcp/pipeline.sh;
# its final stage called gcp/analysis.sh, now gcp/analysis_lora3b.sh. The current pipeline is gcp/pipeline.sh.
# CueMind LoRA 3B pipeline (docs/PLAN_LORA_3B.md, section 8). Runs on the GCP VM as root, started
# by gcp/startup.sh on every boot. Resumable: each finished stage leaves a marker in $ROOT/state.
# A smoke pass (tiny data, 2 training steps, 4 games) runs first, then the full run.
# Progress: gs://<bucket>/progress.txt, gs://<bucket>/heartbeat.txt; final gs://<bucket>/STATUS
# (ALL_DONE, GATE_FAIL or FAILED:<stage>), then the VM shuts itself down.
set -uo pipefail
B=${1:?usage: pipeline.sh <bucket>}
ROOT=/opt/cm; REPO=$ROOT/repo; LOGS=$ROOT/logs; STATE=$ROOT/state
PYG=$REPO/.venv/bin/python; PYT=$ROOT/venv-train/bin/python; HF=$ROOT/hf/qwen2.5-3b-instruct
ROLES="sa offense position safety coordinator"
export HOME=/root PATH="/root/.local/bin:/usr/local/bin:$PATH" PYTHONUNBUFFERED=1
mkdir -p $LOGS $STATE
exec 9>$ROOT/pipeline.lock
flock -n 9 || { echo "pipeline already running"; exit 0; }

up() { gcloud storage cp -q "$1" "gs://$B/$2" > /dev/null 2>&1 || true; }
progress() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/progress.txt; up $ROOT/progress.txt progress.txt; }

sync_out() {
  gcloud storage rsync -r -q $LOGS "gs://$B/out/logs" > /dev/null 2>&1
  for d in v2_lora3b v2_lora3b_check v2_lora3b_check_smoke lora_gate lora_gate_smoke lora_datagen lora_datagen_smoke; do
    [ -d $REPO/results/$d ] && gcloud storage rsync -r -q $REPO/results/$d "gs://$B/out/results/$d" > /dev/null 2>&1
  done
  [ -f $REPO/results/raw_logs_lora3b.zip ] && up $REPO/results/raw_logs_lora3b.zip out/results/raw_logs_lora3b.zip
  for w in work work_smoke; do
    for sub in sft adapters; do
      [ -d $ROOT/$w/$sub ] && gcloud storage rsync -r -q $ROOT/$w/$sub "gs://$B/out/$w/$sub" > /dev/null 2>&1
    done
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
    git clone -q -b lora-3b $ROOT/cuemind.bundle $REPO
  else
    git -C $REPO fetch -q $ROOT/cuemind.bundle lora-3b && git -C $REPO checkout -q -f FETCH_HEAD
  fi
  progress "boot; code $(git -C $REPO log -1 --format='%h %s')"
}

mode_vars() {
  MODE=$1
  if [ "$MODE" = smoke ]; then
    SUF=_smoke; MP=cuemind-smoke; DG=(--seeds 6); GATE_SEEDS=20004-20005; NTRAIN=60; NGATE=20
    TRAIN=(--limit 32 --max-steps 2); THRESH=(); MAXFB=1.0
  else
    SUF=""; MP=cuemind; DG=(); GATE_SEEDS=20270-20299; NTRAIN=4000; NGATE=200
    TRAIN=(); THRESH=(--threshold 0.35); MAXFB=0.05
  fi
  WORK=$ROOT/work$SUF; SFT=$WORK/sft
}
name_of() { case $1 in safety) echo "$MP-risk" ;; *) echo "$MP-$1" ;; esac; }
adapter_of() { [ "$1" = base ] && echo - || echo "$WORK/adapters/$1"; }

write_modelfile() {  # explicit returns: `set -e` does not apply inside run's `if`
  mkdir -p $WORK || return 1
  ollama show --modelfile qwen2.5:3b-instruct > $WORK/base.Modelfile || return 1
  [ "$(grep -c '^FROM ' $WORK/base.Modelfile)" = 1 ] || { echo "expected one FROM line"; return 1; }
  ollama show qwen2.5:3b-instruct | awk '$1 == "quantization" {print $2}' > $WORK/quant.txt
  [ -s $WORK/quant.txt ] || { echo "no quantization found"; return 1; }
  echo "base quantization: $(cat $WORK/quant.txt)"
}

gate_stage() {
  local m=$MODE-gate
  [ -f $STATE/$m.failed ] && finish GATE_FAIL
  [ -f $STATE/$m.done ] && return 0
  echo "$m" > $ROOT/current_stage
  progress "start $m"
  (cd $REPO && $PYG experiments/gate_lora.py --gate $SFT/gate.jsonl --out results/lora_gate$SUF \
      --base qwen2.5:3b-instruct --control "$(name_of base)" --sa "$(name_of sa)" \
      --roles "$(name_of offense),$(name_of position),$(name_of safety),$(name_of coordinator)" \
      "${THRESH[@]}") >> $LOGS/$m.log 2>&1
  local rc=$?
  local summary; summary=$(tail -n +2 $REPO/results/lora_gate$SUF/gate.txt 2>/dev/null | tr '\n' '|')
  if [ $rc -eq 0 ]; then
    touch $STATE/$m.done; progress "done $m: $summary"; sync_out
  elif [ $rc -eq 10 ]; then
    touch $STATE/$m.failed; progress "$m: $summary"; finish GATE_FAIL
  else
    progress "FAILED $m (exit $rc): $(tail -6 $LOGS/$m.log | tr '\n' ' ' | cut -c1-700)"; finish "FAILED:$m"
  fi
}

main() {
  fetch_code
  gcloud storage rm -q "gs://$B/STATUS" > /dev/null 2>&1 || true
  heartbeat &
  run setup bash $REPO/gcp/setup_vm.sh
  for MODE in smoke full; do
    [ -f $STATE/$MODE.complete ] && continue
    mode_vars $MODE
    cd $REPO
    run $MODE-datagen $PYG experiments/run_tournament.py --config experiments/configs/lora_datagen.yaml \
        --out results/lora_datagen$SUF "${DG[@]}"
    run $MODE-build $PYG experiments/build_sft_data.py --zip results/raw_logs_v2.zip \
        --raw-dir results/lora_datagen$SUF/raw --gate-seeds $GATE_SEEDS --n-train $NTRAIN --n-gate $NGATE --out $SFT
    [ -f $STATE/$MODE-train-coordinator.done ] || { systemctl restart ollama; sleep 5; }  # free GPU memory
    for r in $ROLES; do
      run $MODE-train-$r $PYT experiments/train_lora.py --base $HF --data $SFT/$r.jsonl \
          --out $WORK/adapters/$r "${TRAIN[@]}"
    done
    run $MODE-modelfile write_modelfile
    for r in base $ROLES; do
      run $MODE-convert-$r bash $REPO/gcp/convert_one.sh $r "$(adapter_of $r)" "$(name_of $r)" $WORK "$(cat $WORK/quant.txt)"
    done
    gate_stage
    if [ "$MODE" = smoke ]; then
      CFG=$WORK/v2_lora3b_smoke.yaml
      sed -e 's/^exp_id: v2_lora3b/exp_id: v2_lora3b_smoke/' -e 's/"cuemind-/"cuemind-smoke-/g' \
          experiments/configs/v2_lora3b.yaml > $CFG
    else
      CFG=experiments/configs/v2_lora3b.yaml
    fi
    run $MODE-check $PYG experiments/run_tournament.py --config $CFG --seeds 1 --out results/v2_lora3b_check$SUF
    run $MODE-check-verify $PYG gcp/check_games.py results/v2_lora3b_check$SUF 4 $MAXFB
    if [ "$MODE" = full ]; then
      run full-games $PYG experiments/run_tournament.py --config $CFG
      run full-analysis bash $REPO/gcp/analysis.sh $WORK
    else
      for r in base $ROLES; do ollama rm "$(name_of $r)" > /dev/null 2>&1; done
      rm -rf $WORK/gguf $WORK/merged
    fi
    touch $STATE/$MODE.complete
    progress "$MODE pass complete"
  done
  finish ALL_DONE
}

main
