#!/bin/bash
# The original 3 cases, original seeds, the original editor scripts replaying the recorded decisions.
cd "$(dirname "$0")/../../.." || exit 1; source reproduction/guidance/hoi_env.sh; R=reproduction/grab_denoising; unset HOI_CASES
export HOI_PROMPT_TEMPLATE=$PWD/PROMPT_65b52fe.md
run(){ c=$1; tag=$2; space=$3; alpha=$4; gpu=$5; d=$R/$c/$tag; rm -rf $d; mkdir -p $d; cp $R/$c/guidance_wj3_base/phase1.pt $R/$c/guidance_wj3_base/dno.pt $d/
  $HOIPY reproduction/guidance/replay_editor.py $d $c reproduction/grab_denoising/recorded_decisions_3cases.json > logs/replay_${tag}_$c.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$gpu CASE_NAME=$c HOI_GUIDANCE_TAG=$tag HOI_ALPHA=$alpha HOI_EDIT_SPACE=$space $HOIPY reproduction/guidance/grab3_run.py > logs/${tag}_$c.log 2>&1; echo "$c $tag rc=$? $(grep -c replayed logs/replay_${tag}_$c.log) steps"; }
w1(){ for c in s10_pyramidmedium_inspect_1 s10_flute_pass_1 s10_waterbottle_pour_1; do run $c wj3_xt_a02 xt 0.2 1; run $c wj3_xt_a05 xt 0.5 1; done; }
w3(){ for c in s10_pyramidmedium_inspect_1 s10_flute_pass_1 s10_waterbottle_pour_1; do run $c wj3_x0_a02 x0 0.2 3; run $c wj3_x0_a05 x0 0.5 3; done; }
w1 & w3 &
wait; echo "WJ3 REPLAY DONE"
