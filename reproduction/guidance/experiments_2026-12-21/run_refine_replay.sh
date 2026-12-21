#!/bin/bash
# Replays the recorded decisions of the 10 action-recognition failure cases (x_t, alpha 0.5, all 8 steps) with
# the contact re-optimisation of grab3_impl.py (HOI_REFINE_*) switched on. No agent calls. One job per GPU.
#   bash run_refine_replay.sh "0 1 3" "tag:refine_steps:iters:keep ..."
cd "$(dirname "$0")/../../.." || exit 1; source reproduction/guidance/hoi_env.sh; R=reproduction/grab_denoising; mkdir -p logs
export HOI_CASES=cases_115.json HOI_PROMPT_TEMPLATE=reproduction/guidance/prompts/replay_placeholder.md
GPUS=(${1:-0 1 3}); SRC=tool_v2_a05_ira10
CONFIGS=${2:-"rf_all_k1:1,2,3,4,5,6,7,8:30:1 rf_last_k1:8:60:1"}   # optional 5th and 6th fields: joints (HOI_REFINE_JOINTS), alpha
CASES=$($HOIPY -c "import json;print(' '.join(p.split('__')[4] for p in json.load(open('$R/cases_ira10.json'))))")
run(){ c=$1; IFS=: read tag rsteps iters keep joints alpha <<< "$2"; gpu=$3; d=$R/$c/$tag
  [ -f $d/guided_sd.pt ] && return; rm -rf $d; mkdir -p $d; cp $R/$c/guidance_base115/phase1.pt $R/$c/guidance_base115/dno.pt $d/
  $HOIPY reproduction/guidance/delta_replay_editor.py $d $R/$c/$SRC "" > logs/rf_editor_${tag}_$c.log 2>&1 &
  ed=$!
  CUDA_VISIBLE_DEVICES=$gpu CASE_NAME=$c HOI_GUIDANCE_TAG=$tag HOI_ALPHA=${alpha:-0.5} HOI_REFINE_JOINTS=$joints HOI_REFINE_STEPS=$rsteps HOI_REFINE_ITERS=$iters HOI_REFINE_KEEP=$keep $HOIPY reproduction/guidance/grab3_run.py > logs/rf_${tag}_$c.log 2>&1
  echo "$(date +%H:%M:%S) $c $tag rc=$? $(grep -c '^REFINE' logs/rf_${tag}_$c.log) refined steps"; kill $ed 2>/dev/null; }
JOBS=(); for cfg in $CONFIGS; do for c in $CASES; do JOBS+=("$c $cfg"); done; done
worker(){ w=$1; for i in "${!JOBS[@]}"; do [ $((i % ${#GPUS[@]})) -eq $w ] && run ${JOBS[$i]} ${GPUS[$w]}; done; }
for w in "${!GPUS[@]}"; do worker $w & done
wait; echo "REFINE REPLAY DONE $(date +%H:%M:%S)"
