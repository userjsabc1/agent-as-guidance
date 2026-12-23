#!/bin/bash
# Baselines (DNO + unedited sampling) for all 115 test cases, tag guidance_base115. No agent calls.
cd "$(dirname "$0")/../.." || exit 1; source reproduction/guidance/hoi_env.sh; mkdir -p /tmp/hoidini_tmp logs
R=reproduction/grab_denoising; TAG=guidance_base115; export HOI_CASES=cases_115.json
rm -f $R/_stop_$TAG
nohup $HOIPY reproduction/guidance/passthrough_editor.py $R $TAG > logs/dummy_$TAG.log 2>&1 &
mapfile -t CASES < <(python3 -c "import json;[print(p.split(\"__\")[4]) for p in json.load(open(\"$R/cases_115.json\"))]")
worker(){ gpu=$1; off=$2; for ((k=off;k<${#CASES[@]};k+=3)); do c=${CASES[$k]}
  [ -f $R/$c/$TAG/final.npy ] && continue; mkdir -p $R/$c/$TAG
  CUDA_VISIBLE_DEVICES=$gpu CASE_NAME=$c HOI_GUIDANCE_TAG=$TAG $HOIPY reproduction/guidance/grab3_run.py > logs/base115_$c.log 2>&1
  echo "$(date +%H:%M:%S) gpu$gpu $c rc=$?"; done; }
worker 0 0 & worker 1 1 & worker 3 2 &
wait; touch $R/_stop_$TAG; echo "SCREEN115 DONE $(date +%H:%M:%S)"
