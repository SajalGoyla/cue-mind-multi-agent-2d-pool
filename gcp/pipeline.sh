#!/usr/bin/env bash
# CueMind v3-B fine-tuning pipeline (docs/PLAN_LORA_V3B.md, section 8). Runs on the GCP VM as
# root, started by gcp/startup.sh on every boot. Resumable: each finished stage leaves a marker in
# $ROOT/state, training resumes from its last checkpoint and games already played are kept.
# A smoke pass (tiny data, 2 training steps, 12 held-out positions, 1 seed per game cell) runs
# first, then the full run. Progress: gs://<bucket>/progress.txt and heartbeat.txt; final
# gs://<bucket>/STATUS (ALL_DONE or FAILED:<stage>), then the VM shuts itself down.
set -uo pipefail
B=${1:?usage: pipeline.sh <bucket>}
BRANCH=game-memory  # lora-v3b plus the memory code (unused here) and the cache fix for 8 workers
ROOT=/opt/cm; REPO=$ROOT/repo; LOGS=$ROOT/logs; STATE=$ROOT/state
PYG=$REPO/.venv/bin/python; PYT=$ROOT/venv-train/bin/python; HF=$ROOT/hf/qwen2.5-3b-instruct
BASE=qwen2.5:3b-instruct
SA_CELLS="ft_v2_sa_prompted ft_v2_sa_tuned ft_v3b_sa_prompted ft_v3b_sa_tuned"
MA_CELLS="ft_v3b_ma_prompted ft_v3b_ma_tuned"
export HOME=/root PATH="/root/.local/bin:/usr/local/bin:$PATH" PYTHONUNBUFFERED=1
mkdir -p $LOGS $STATE
exec 9>$ROOT/pipeline.lock
flock -n 9 || { echo "pipeline already running"; exit 0; }

up() { gcloud storage cp -q "$1" "gs://$B/$2" > /dev/null 2>&1 || true; }
progress() { echo "$(date -u +%FT%TZ) $*" >> $ROOT/progress.txt; up $ROOT/progress.txt progress.txt; }

sync_out() {
  gcloud storage rsync -r -q $LOGS "gs://$B/out/logs" > /dev/null 2>&1
  for d in $REPO/results/ft_*; do
    [ -d "$d" ] && gcloud storage rsync -r -q "$d" "gs://$B/out/results/$(basename $d)" > /dev/null 2>&1
  done
  [ -f $REPO/results/raw_logs_ft_v3b.zip ] && up $REPO/results/raw_logs_ft_v3b.zip out/results/raw_logs_ft_v3b.zip
  for w in work work_smoke; do
    for sub in sft adapters; do
      [ -d $ROOT/$w/$sub ] && gcloud storage rsync -r -q -x '.*\.ckpt.*' $ROOT/$w/$sub "gs://$B/out/$w/$sub" > /dev/null 2>&1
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
    git clone -q -b $BRANCH $ROOT/cuemind.bundle $REPO
  else
    git -C $REPO fetch -q $ROOT/cuemind.bundle $BRANCH && git -C $REPO checkout -q -f FETCH_HEAD
  fi
  progress "boot; code $(git -C $REPO log -1 --format='%h %s')"
}

fetch_inputs() {  # the SA adapter trained in the v2 LoRA run (numbers hidden)
  mkdir -p $ROOT/inputs && gcloud storage rsync -r -q "gs://$B/inputs/sa_v2" $ROOT/inputs/sa_v2 \
    && test -f $ROOT/inputs/sa_v2/adapter_model.safetensors && ls -la $ROOT/inputs/sa_v2
}

mode_vars() {
  MODE=$1
  if [ "$MODE" = smoke ]; then
    SUF=_smoke; MP=cuemind-smoke; NTRAIN=40; GATE=(--n-gate 12); TRAIN=(--limit 24 --max-steps 2)
    NOM=(--limit 24 --max-examples 12 --chunk 12); EVAL=(--limit 12); SEEDS=(--seeds 1); EXPECT=2; MAXFB=1.0
  else
    SUF=""; MP=cuemind; NTRAIN=4000; GATE=(); TRAIN=(); NOM=(--max-examples 3000)
    EVAL=(); SEEDS=(); EXPECT=120; MAXFB=0.05
  fi
  WORK=$ROOT/work$SUF; SFT=$WORK/sft
}
name_of() { case $1 in safety) echo "$MP-risk" ;; sa_v2) echo "$MP-sa-v2" ;; sa_v3b) echo "$MP-sa-v3b" ;; *) echo "$MP-$1" ;; esac; }
adapter_of() { case $1 in base) echo - ;; sa_v2) echo $ROOT/inputs/sa_v2 ;; *) echo "$WORK/adapters/$1" ;; esac; }

write_modelfile() {  # explicit returns: `set -e` does not apply inside run's `if`
  mkdir -p $WORK || return 1
  ollama show --modelfile $BASE > $WORK/base.Modelfile || return 1
  [ "$(grep -c '^FROM ' $WORK/base.Modelfile)" = 1 ] || { echo "expected one FROM line"; return 1; }
  ollama show $BASE | awk '$1 == "quantization" {print $2}' > $WORK/quant.txt
  [ -s $WORK/quant.txt ] || { echo "no quantization found"; return 1; }
  echo "base quantization: $(cat $WORK/quant.txt)"
}

train_stage() {  # train_stage <adapter> <data>; Ollama is restarted first to free GPU memory
  [ -f $STATE/$MODE-train-$1.done ] && return 0
  systemctl restart ollama; sleep 5
  run $MODE-train-$1 $PYT experiments/train_lora.py --base $HF --data $2 --out $WORK/adapters/$1 \
      --max-len 4608 "${TRAIN[@]}"
}

convert_stage() {
  run $MODE-convert-$1 bash $REPO/gcp/convert_one.sh $1 "$(adapter_of $1)" "$(name_of $1)" $WORK "$(cat $WORK/quant.txt)"
}

game_stage() {  # one game cell: Stat vs one system, then a completeness and fallback check
  local cell=$1 cfg=experiments/configs/$1.yaml
  if [ "$MODE" = smoke ]; then
    cfg=$WORK/$cell.yaml
    sed -e "s/^exp_id: $cell/exp_id: ${cell}_smoke/" -e 's/"cuemind-/"cuemind-smoke-/g' \
        experiments/configs/$cell.yaml > $cfg
  fi
  run $MODE-games-$cell $PYG experiments/run_tournament.py --config $cfg "${SEEDS[@]}" --out results/$cell$SUF
  run $MODE-verify-$cell $PYG gcp/check_games.py results/$cell$SUF $EXPECT $MAXFB
}

eval_sa() {
  $PYG experiments/eval_decisions.py --positions $SFT/gate.jsonl --out results/ft_eval_sa$SUF "${EVAL[@]}" \
    --max-fallback $MAXFB \
    --system "SA-v2 prompted|sa|geometry|$BASE" \
    --system "SA-v2 fine-tuned|sa|geometry|$(name_of sa_v2)" \
    --system "SA-v3B prompted|sa|forecasts|$BASE" \
    --system "SA-v3B prompted (our conversion)|sa|forecasts|$(name_of base)" \
    --system "SA-v3B fine-tuned|sa|forecasts|$(name_of sa_v3b)" \
    --compare "SA-v3B fine-tuned,SA-v3B prompted" --compare "SA-v2 fine-tuned,SA-v2 prompted" \
    --compare "SA-v3B prompted,SA-v2 prompted" --compare "SA-v3B fine-tuned,SA-v2 fine-tuned" \
    --control "SA-v3B prompted (our conversion),SA-v3B prompted"
}

eval_ma() {
  local roles; roles="$(name_of offense),$(name_of position),$(name_of safety),$(name_of coordinator)"
  $PYG experiments/eval_decisions.py --positions $SFT/gate.jsonl --out results/ft_eval_ma$SUF "${EVAL[@]}" \
    --max-fallback $MAXFB \
    --system "SA-v3B prompted|sa|forecasts|$BASE" \
    --system "SA-v3B fine-tuned|sa|forecasts|$(name_of sa_v3b)" \
    --system "MA-v3B prompted|ma|forecasts|$BASE" \
    --system "MA-v3B fine-tuned|ma|forecasts|$roles" \
    --compare "MA-v3B fine-tuned,MA-v3B prompted" --compare "MA-v3B fine-tuned,SA-v3B fine-tuned" \
    --compare "MA-v3B prompted,SA-v3B prompted"
}

main() {
  fetch_code
  gcloud storage rm -q "gs://$B/STATUS" > /dev/null 2>&1 || true
  heartbeat &
  run setup bash $REPO/gcp/setup_vm.sh
  run inputs fetch_inputs
  for MODE in smoke full; do
    [ -f $STATE/$MODE.complete ] && continue
    mode_vars $MODE
    cd $REPO
    # --- single agent: the 2 x 2 (numbers hidden / shown x prompted / fine-tuned) ---
    run $MODE-build $PYG experiments/build_sft_data.py --zip results/raw_logs_v2.zip \
        --zip results/raw_logs_lora_datagen.zip --gate-seeds 20270-20299 --n-train $NTRAIN "${GATE[@]}" \
        --info forecasts --no-teacher-coordinator --check-zip results/raw_logs_v3.zip --out $SFT
    train_stage sa_v3b $SFT/sa.jsonl
    run $MODE-modelfile write_modelfile
    for r in base sa_v2 sa_v3b; do convert_stage $r; done
    run $MODE-eval-sa eval_sa
    for c in $SA_CELLS; do game_stage $c; done
    [ "$MODE" = full ] && run full-analysis-sa bash $REPO/gcp/analysis.sh $WORK
    # --- team: specialists, then the coordinator on the trained specialists' real nominations ---
    for r in offense position safety; do train_stage $r $SFT/$r.jsonl; done
    for r in offense position safety; do convert_stage $r; done
    run $MODE-nominate $PYG experiments/nominate_coordinator.py --positions $SFT/train_positions.jsonl \
        --roles "$(name_of offense),$(name_of position),$(name_of safety)" --info forecasts \
        --out $SFT/coordinator.jsonl "${NOM[@]}"
    train_stage coordinator $SFT/coordinator.jsonl
    convert_stage coordinator
    run $MODE-eval-ma eval_ma
    for c in $MA_CELLS; do game_stage $c; done
    if [ "$MODE" = full ]; then
      run full-analysis bash $REPO/gcp/analysis.sh $WORK
    else
      for r in base sa_v2 sa_v3b offense position safety coordinator; do ollama rm "$(name_of $r)" > /dev/null 2>&1; done
      rm -rf $WORK/gguf $WORK/merged
    fi
    touch $STATE/$MODE.complete
    progress "$MODE pass complete"
  done
  finish ALL_DONE
}

main
