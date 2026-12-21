#!/bin/bash
# Replays the recorded decisions of the 10 action-recognition failure cases (tag tool_v2_a05_ira10) under
# other blend weights, step subsets and edit spaces. No agent calls. One job per GPU.
#   bash run_delta_replay.sh "0 1 3"        (GPU ids)
cd "$(dirname "$0")/../../.." || exit 1; source reproduction/guidance/hoi_env.sh; R=reproduction/grab_denoising; mkdir -p logs
export HOI_CASES=cases_115.json HOI_PROMPT_TEMPLATE=reproduction/guidance/prompts/replay_placeholder.md
GPUS=(${1:-0 1 3}); SRC=tool_v2_a05_ira10
CASES=$($HOIPY -c "import json;print(' '.join(p.split('__')[4] for p in json.load(open('$R/cases_ira10.json'))))")
# tag space alpha steps
CONFIGS="rp_xt_a05_all:xt:0.5: rp_xt_a02_all:xt:0.2: rp_xt_a03_all:xt:0.3: rp_xt_a05_first4:xt:0.5:1,2,3,4 rp_xt_a05_last4:xt:0.5:5,6,7,8 rp_xt_a05_last1:xt:0.5:8 rp_x0_a05_all:x0:0.5:"
run(){ c=$1; IFS=: read tag space alpha steps <<< "$2"; gpu=$3; d=$R/$c/$tag
  [ -f $d/guided_sd.pt ] && return; rm -rf $d; mkdir -p $d; cp $R/$c/guidance_base115/phase1.pt $R/$c/guidance_base115/dno.pt $d/
  $HOIPY reproduction/guidance/delta_replay_editor.py $d $R/$c/$SRC "$steps" > logs/rp_editor_${tag}_$c.log 2>&1 &
  ed=$!
  CUDA_VISIBLE_DEVICES=$gpu CASE_NAME=$c HOI_GUIDANCE_TAG=$tag HOI_ALPHA=$alpha HOI_EDIT_SPACE=$space $HOIPY reproduction/guidance/grab3_run.py > logs/rp_${tag}_$c.log 2>&1
  echo "$(date +%H:%M:%S) $c $tag rc=$? $(grep -c 'replayed.*True' logs/rp_editor_${tag}_$c.log) edited steps"; kill $ed 2>/dev/null; }
JOBS=(); for cfg in $CONFIGS; do for c in $CASES; do JOBS+=("$c $cfg"); done; done
worker(){ w=$1; for i in "${!JOBS[@]}"; do [ $((i % ${#GPUS[@]})) -eq $w ] && run ${JOBS[$i]} ${GPUS[$w]}; done; }
for w in "${!GPUS[@]}"; do worker $w & done
wait; echo "DELTA REPLAY DONE $(date +%H:%M:%S)"
