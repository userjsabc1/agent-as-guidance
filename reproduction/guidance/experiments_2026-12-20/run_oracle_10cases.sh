#!/bin/bash
# Oracle check on all 10 cases: hand each case's own baseline back as the edit at every step, in x_t space and in x0 space.
cd "$(dirname "$0")/../../.." || exit 1; source reproduction/guidance/hoi_env.sh; R=reproduction/grab_denoising; export HOI_CASES=cases_10.json
mapfile -t CASES < <(python3 -c "import json;[print(p.split(\"__\")[4]) for p in json.load(open(\"$R/cases_10.json\"))]")
run(){ c=$1; tag=$2; space=$3; gpu=$4; d=$R/$c/$tag; rm -rf $d; mkdir -p $d; cp $R/$c/guidance_dno/phase1.pt $R/$c/guidance_dno/dno.pt $d/
  $HOIPY reproduction/guidance/experiments_2026-12-20/oracle_editor.py $d $R/$c/guidance_dno/baseline.npy 1,2,3,4,5,6,7,8 > logs/or10_${tag}_$c.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$gpu CASE_NAME=$c HOI_GUIDANCE_TAG=$tag HOI_ALPHA=0.5 HOI_EDIT_SPACE=$space $HOIPY reproduction/guidance/grab3_run.py > logs/$tag_$c.log 2>&1; echo "$c $tag rc=$?"; }
worker(){ gpu=$1; off=$2; for ((k=off;k<${#CASES[@]};k+=2)); do run ${CASES[$k]} oracle10_xt xt $gpu; run ${CASES[$k]} oracle10_x0 x0 $gpu; done; }
worker 1 0 & worker 3 1 &
wait; echo "ORACLE10 DONE"
