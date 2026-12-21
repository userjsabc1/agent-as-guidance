#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=/tmp/hoidini_eval_deps:.
export GRAB_ORIG_DATA_PATH="${GRAB_ORIG_DATA_PATH:?Set GRAB_ORIG_DATA_PATH}"
export SMPL_MODELS_DATA=$PWD/../chois_release/pretrained_models/processed_data/smpl_all_models
export TMP_DIR=/tmp/hoidini_tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
exec "${HOI_PYTHON:-python}" -u hoidini/eval/eval.py --out_path reproduction/grab "$@"
