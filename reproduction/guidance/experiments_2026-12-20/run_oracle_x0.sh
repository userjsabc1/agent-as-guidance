# As run on 2026-12-20 from the repo root, with oracle_editor.py copied to the repo root. No agent calls.
cd "$(dirname "$0")/../../.." || exit 1; source reproduction/guidance/hoi_env.sh; C=s10_hammer_use_3; R=reproduction/grab_denoising/$C; export HOI_CASES=cases.json
run(){ tag=$1; alpha=$2; steps=$3; gpu=$4; space=$5; eps=$6; target=$7; rm -rf $R/$tag; mkdir -p $R/$tag; cp $R/guidance_dno/phase1.pt $R/guidance_dno/dno.pt $R/$tag/
  $HOIPY oracle_editor.py $R/$tag $target "$steps" > logs/oracle_$tag.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$gpu CASE_NAME=$C HOI_GUIDANCE_TAG=$tag HOI_ALPHA=$alpha HOI_EDIT_SPACE=$space HOI_EPS=$eps $HOIPY reproduction/guidance/grab3_run.py > logs/$tag.log 2>&1; echo "$tag rc=$?"; }
B=$R/guidance_dno/baseline.npy
for spec in "x0none 1.0 - x0 rederive" "x0_a10_all_re 1.0 1,2,3,4,5,6,7,8 x0 rederive" "x0_a10_all_keep 1.0 1,2,3,4,5,6,7,8 x0 keep" "x0_a05_all_re 0.5 1,2,3,4,5,6,7,8 x0 rederive"; do
  set -- $spec; st=$3; [ "$st" = "-" ] && st=""
  while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU) -lt 2600 ]; do sleep 5; done
  run oracle_$1 $2 "$st" $GPU $4 $5 $B
done
