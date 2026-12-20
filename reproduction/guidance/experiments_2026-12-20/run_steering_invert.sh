# As run on 2026-12-20 from the repo root, with oracle_editor.py copied to the repo root. No agent calls.
cd "$(dirname "$0")/../../.." || exit 1; source reproduction/guidance/hoi_env.sh; C=s10_hammer_use_3; R=reproduction/grab_denoising/$C; export HOI_CASES=cases.json
run(){ tag=$1; alpha=$2; steps=$3; target=$4; rm -rf $R/$tag; mkdir -p $R/$tag; cp $R/guidance_dno/phase1.pt $R/guidance_dno/dno.pt $R/$tag/
  while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0) -lt 3400 ]; do sleep 5; done
  $HOIPY oracle_editor.py $R/$tag $target "$steps" > logs/oracle_$tag.log 2>&1 &
  CUDA_VISIBLE_DEVICES=0 CASE_NAME=$C HOI_GUIDANCE_TAG=$tag HOI_ALPHA=$alpha HOI_EDIT_SPACE=x0 HOI_EPS=invert $HOIPY reproduction/guidance/grab3_run.py > logs/$tag.log 2>&1; echo "$tag rc=$?"; }
T=$R/steer_target.npy; B=$R/guidance_dno/baseline.npy
run inv_base_1to8_a10 1.0 1,2,3,4,5,6,7,8 $B
run inv_base_1to7_a10 1.0 1,2,3,4,5,6,7 $B
run inv_st_1to7_a10 1.0 1,2,3,4,5,6,7 $T
run inv_st_1to4_a10 1.0 1,2,3,4 $T
run inv_st_1only_a10 1.0 1 $T
run inv_st_4only_a10 1.0 4 $T
run inv_st_1to7_a05 0.5 1,2,3,4,5,6,7 $T
run inv_st_1to4_a05 0.5 1,2,3,4 $T
grep -h alphas_cumprod logs/inv_st_1to7_a10.log | head -1
