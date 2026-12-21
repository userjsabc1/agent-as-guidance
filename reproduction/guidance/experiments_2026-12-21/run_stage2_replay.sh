#!/bin/bash
# Two stages: (1) replay of the recorded per-step edits of the 10 action-recognition failure cases (x_t, all
# 8 steps), (2) the separate contact stage of grab3_impl.py (HOI_STAGE2_*). No agent calls. One job per GPU.
#   bash run_stage2_replay.sh "0 1 3" "tag:alpha:iters:joints ..."
cd "$(dirname "$0")/../../.." || exit 1; source reproduction/guidance/hoi_env.sh; R=reproduction/grab_denoising; mkdir -p logs
export HOI_CASES=cases_115.json HOI_PROMPT_TEMPLATE=reproduction/guidance/prompts/replay_placeholder.md
GPUS=(${1:-0 1 3}); SRC=tool_v2_a05_ira10
CONFIGS=${2:-"s2_a05_arm:0.5:150:18-51 s2_a03_arm:0.3:150:18-51"}
CASES=$($HOIPY -c "import json;print(' '.join(p.split('__')[4] for p in json.load(open('$R/cases_ira10.json'))))")
run(){ c=$1; IFS=: read tag alpha iters joints <<< "$2"; gpu=$3; d=$R/$c/$tag
  [ -f $d/guided_sd.pt ] && return; rm -rf $d; mkdir -p $d; cp $R/$c/guidance_base115/phase1.pt $R/$c/guidance_base115/dno.pt $d/
  $HOIPY reproduction/guidance/delta_replay_editor.py $d $R/$c/$SRC "" > logs/s2_editor_${tag}_$c.log 2>&1 &
  ed=$!
  CUDA_VISIBLE_DEVICES=$gpu CASE_NAME=$c HOI_GUIDANCE_TAG=$tag HOI_ALPHA=$alpha HOI_STAGE2_ITERS=$iters HOI_STAGE2_JOINTS=$joints $HOIPY reproduction/guidance/grab3_run.py > logs/s2_${tag}_$c.log 2>&1
  echo "$(date +%H:%M:%S) $c $tag rc=$? $(grep 'STAGE2 max' logs/s2_${tag}_$c.log)"; kill $ed 2>/dev/null; }
JOBS=(); for cfg in $CONFIGS; do for c in $CASES; do JOBS+=("$c $cfg"); done; done
worker(){ w=$1; for i in "${!JOBS[@]}"; do [ $((i % ${#GPUS[@]})) -eq $w ] && run ${JOBS[$i]} ${GPUS[$w]}; done; }
for w in "${!GPUS[@]}"; do worker $w & done
wait; echo "STAGE2 REPLAY DONE $(date +%H:%M:%S)"
