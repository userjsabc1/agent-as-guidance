# Environment for running the HOIDiNi guidance scripts from the repo root. HOI_ROOT holds hoidini_data, the
# DistilBERT tokenizer directory and the virtualenv; the repo expects ./hoidini_data (symlink it).
HOI_ROOT="${HOI_ROOT:-$HOME/work}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HOI_BERT_PATH=$HOI_ROOT/distilbert
export GRAB_DATA_PATH=$HOI_ROOT/hoidini_data/datasets/GRAB_RETARGETED_compressed SMPL_MODELS_DATA=$HOI_ROOT/hoidini_data/smpl_models
export MANO_SMPLX_VERTEX_IDS_PATH=$HOI_ROOT/hoidini_data/datasets/MANO_SMPLX_vertex_ids.pkl TMP_DIR=/tmp/hoidini_tmp PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
HOIPY=$HOI_ROOT/.venv-hoidini/bin/python
