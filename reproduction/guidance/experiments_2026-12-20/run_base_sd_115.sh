#!/bin/bash
# Add base_sd.pt (state for the official evaluation) to every case of a baseline tag; DNO is read from cache.
cd "$(dirname "$0")/../../.." || exit 1; source reproduction/guidance/hoi_env.sh; R=reproduction/grab_denoising; TAG=guidance_base115; export HOI_CASES=cases_115.json HOI_BASELINE_ONLY=1
mapfile -t CASES < <(python3 -c "import json;[print(p.split(\"__\")[4]) for p in json.load(open(\"$R/cases_115.json\"))]")
worker(){ gpu=$1; off=$2; for ((k=off;k<${#CASES[@]};k+=3)); do c=${CASES[$k]}; [ -f $R/$c/$TAG/base_sd.pt ] && continue
  cp $R/$c/$TAG/baseline.npy /tmp/chk_$c.npy
  CUDA_VISIBLE_DEVICES=$gpu CASE_NAME=$c HOI_GUIDANCE_TAG=$TAG $HOIPY reproduction/guidance/grab3_run.py > logs/basesd_$c.log 2>&1; rc=$?
  same=$($HOIPY -c "import numpy as np;a=np.load('/tmp/chk_$c.npy');b=np.load('$R/$c/$TAG/baseline.npy');print(all(np.array_equal(a[k],b[k]) for k in a.dtype.names))" 2>/dev/null)
  echo "$(date +%H:%M:%S) gpu$gpu $c rc=$rc same_baseline=$same"; rm -f /tmp/chk_$c.npy; done; }
worker 0 0 & worker 1 1 & worker 3 2 &
wait; echo "BASESD DONE $(date +%H:%M:%S)"
