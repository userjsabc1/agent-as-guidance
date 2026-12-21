#!/bin/bash
# HOIDiNi environment for GPUs that need a recent CUDA build (e.g. RTX PRO 6000 Blackwell): torch 2.9.1+cu128
# instead of the pinned 2.5.1+cu121 of setup.sh. Uses uv. Run from the directory that should hold the venv.
#   bash setup_cu128.sh /path/to/repo
set -u
REPO="${1:?path to the HOIDiNi repo}"; UV="${UV:-uv}"; V="$PWD/.venv-hoidini"; P="$V/bin/python"
step(){ name=$1; shift; echo "=== $name"; "$@" && echo "STEP_OK $name" || echo "STEP_FAILED $name"; }
step venv $UV venv --python 3.11 "$V"
step torch $UV pip install -p $P torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu128
step buildtools $UV pip install -p $P pip "setuptools<81" wheel cython "numpy==1.23.1"
step chumpy $UV pip install -p $P --no-build-isolation chumpy
grep -viE "^(torch-cluster|torch-geometric|bps-torch|torch|torchvision|torchaudio|pytorch3d)([=<> ]|$)" "$REPO/requirements.txt" > /tmp/requirements.rest.txt
step requirements $UV pip install -p $P -r /tmp/requirements.rest.txt
step torch-geometric $UV pip install -p $P torch-geometric
step torch-cluster $UV pip install -p $P torch-cluster -f https://data.pyg.org/whl/torch-2.9.0+cu128.html --only-binary torch-cluster
step pytorch3d $UV pip install -p $P --extra-index-url https://miropsota.github.io/torch_packages_builder --index-strategy unsafe-best-match "pytorch3d==0.7.9+pt2.9.1cu128"
step chamfer $UV pip install -p $P --no-build-isolation "git+https://github.com/otaheri/chamfer_distance"
step bps_torch $UV pip install -p $P --no-build-isolation "git+https://github.com/otaheri/bps_torch"
step clip $UV pip install -p $P "git+https://github.com/openai/CLIP.git"
step torch-again $UV pip install -p $P torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu128
step import-check $P -c "import torch,numpy,pytorch3d,torch_cluster,torch_geometric,bps_torch,chamfer_distance,bpy,smplx,hydra,open3d,trimesh,clip;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'numpy',numpy.__version__)"
