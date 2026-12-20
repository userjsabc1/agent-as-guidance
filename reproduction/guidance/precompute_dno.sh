#!/bin/bash
# DNO (both phases) + baseline for every case in cases.json, with the passthrough editor, into tag guidance_dno.
# One worker per GPU; edit the worker lines for the GPUs that are free. Costs no agent calls.
cd "$(dirname "$0")/../.." || exit 1; source reproduction/guidance/hoi_env.sh; mkdir -p /tmp/hoidini_tmp logs
R=reproduction/grab_denoising; TAG=guidance_dno
rm -f $R/_stop_$TAG
nohup $HOIPY reproduction/guidance/passthrough_editor.py $R $TAG > logs/dummy_$TAG.log 2>&1 &
mapfile -t CASES < <(python3 -c "import json;[print(p.split(\"__\")[4]) for p in json.load(open(\"$R/${HOI_CASES:-cases.json}\"))]")
worker(){ gpu=$1; shift; for c in "$@"; do
  if [ -f $R/$c/$TAG/final.npy ]; then echo "skip $c"; continue; fi
  mkdir -p $R/$c/$TAG; echo "$(date +%H:%M:%S) gpu$gpu start $c"
  CUDA_VISIBLE_DEVICES=$gpu CASE_NAME=$c HOI_GUIDANCE_TAG=$TAG HOI_ALPHA=0.2 $HOIPY reproduction/guidance/grab3_run.py > logs/dno_$c.log 2>&1
  echo "$(date +%H:%M:%S) gpu$gpu done $c rc=$?"; done; }
worker 0 ${CASES[0]} ${CASES[3]} ${CASES[6]} ${CASES[9]} &
worker 1 ${CASES[1]} ${CASES[4]} ${CASES[7]} &
worker 3 ${CASES[2]} ${CASES[5]} ${CASES[8]} &
wait; touch $R/_stop_$TAG; echo "PRECOMPUTE DONE $(date +%H:%M:%S)"
