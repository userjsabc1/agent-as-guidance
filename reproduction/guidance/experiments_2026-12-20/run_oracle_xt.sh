# As run on 2026-12-20 from the repo root, with oracle_editor.py copied to the repo root. No agent calls.
cd "$(dirname "$0")/../../.." || exit 1; source reproduction/guidance/hoi_env.sh; C=s10_hammer_use_3; R=reproduction/grab_denoising/$C
run(){ tag=$1; alpha=$2; steps=$3; gpu=$4; rm -rf $R/$tag; mkdir -p $R/$tag; cp $R/guidance_dno/phase1.pt $R/guidance_dno/dno.pt $R/$tag/
  $HOIPY oracle_editor.py $R/$tag $R/guidance_dno/baseline.npy "$steps" > logs/oracle_$tag.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$gpu CASE_NAME=$C HOI_GUIDANCE_TAG=$tag HOI_ALPHA=$alpha $HOIPY reproduction/guidance/grab3_run.py > logs/$tag.log 2>&1; echo "$tag rc=$?"; }
run oracle_a05_all 0.5 1,2,3,4,5,6,7,8 0 &
run oracle_a10_all 1.0 1,2,3,4,5,6,7,8 1 &
run oracle_a05_last2 0.5 7,8 3 &
wait
run oracle_a10_last1 1.0 8 0 &
run oracle_a05_first4 0.5 1,2,3,4 1 &
wait
