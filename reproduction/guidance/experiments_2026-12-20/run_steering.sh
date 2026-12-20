# As run on 2026-12-20 from the repo root, with oracle_editor.py copied to the repo root. No agent calls.
cd "$(dirname "$0")/../../.." || exit 1; source reproduction/guidance/hoi_env.sh; C=s10_hammer_use_3; R=reproduction/grab_denoising/$C; export HOI_CASES=cases.json
$HOIPY - <<'PY'
import numpy as np
from scipy.spatial.transform import Rotation as Rot
b=np.load("reproduction/grab_denoising/s10_hammer_use_3/guidance_dno/baseline.npy"); t=b.copy()
w=np.zeros(115); fr=np.arange(40,81); w[40:81]=0.5-0.5*np.cos(2*np.pi*(fr-40)/40)   # smooth bump, frames 40-80
for f in range(115):
    if w[f]>0:
        for jnt,ax in ((19,[0,0,1]),(17,[0,1,0])):   # right elbow and right shoulder, up to 30 deg
            t["pose_axis_angle"][f,jnt]=(Rot.from_rotvec(b["pose_axis_angle"][f,jnt])*Rot.from_rotvec(np.radians(30*w[f])*np.array(ax,float))).as_rotvec()
np.save("reproduction/grab_denoising/s10_hammer_use_3/steer_target.npy",t)
PY
run(){ tag=$1; alpha=$2; steps=$3; space=$4; eps=$5; rm -rf $R/$tag; mkdir -p $R/$tag; cp $R/guidance_dno/phase1.pt $R/guidance_dno/dno.pt $R/$tag/
  while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0) -lt 3400 ]; do sleep 5; done
  $HOIPY oracle_editor.py $R/$tag $R/steer_target.npy "$steps" > logs/oracle_$tag.log 2>&1 &
  CUDA_VISIBLE_DEVICES=0 CASE_NAME=$C HOI_GUIDANCE_TAG=$tag HOI_ALPHA=$alpha HOI_EDIT_SPACE=$space HOI_EPS=$eps $HOIPY reproduction/guidance/grab3_run.py > logs/$tag.log 2>&1; echo "$tag rc=$?"; }
run st_x0_re_1to8_a10 1.0 1,2,3,4,5,6,7,8 x0 rederive
run st_x0_re_1to7_a10 1.0 1,2,3,4,5,6,7 x0 rederive
run st_x0_keep_1to7_a10 1.0 1,2,3,4,5,6,7 x0 keep
run st_x0_re_1to4_a10 1.0 1,2,3,4 x0 rederive
run st_x0_keep_1to4_a10 1.0 1,2,3,4 x0 keep
run st_x0_re_8only_a10 1.0 8 x0 rederive
run st_x0_re_1to8_a05 0.5 1,2,3,4,5,6,7,8 x0 rederive
run st_x0_re_1to7_a05 0.5 1,2,3,4,5,6,7 x0 rederive
run st_x0_re_8only_a05 0.5 8 x0 rederive
run st_xt_1to8_a05 0.5 1,2,3,4,5,6,7,8 xt rederive
run st_xt_1to7_a10 1.0 1,2,3,4,5,6,7 xt rederive
$HOIPY - <<'PY'
import numpy as np, glob, os
from scipy.spatial.transform import Rotation as Rot
C="reproduction/grab_denoising/s10_hammer_use_3"; b=np.load(C+"/guidance_dno/baseline.npy"); t=np.load(C+"/steer_target.npy")
rv=lambda a,j,fr: Rot.from_rotvec(a["pose_axis_angle"][fr][:,j])
fr=np.arange(40,81); other=[j for j in range(1,22) if j not in (17,19)]
def score(f):
    s=[]
    for j in (17,19):
        d_t=(rv(b,j,fr).inv()*rv(t,j,fr)).as_rotvec(); d_f=(rv(b,j,fr).inv()*rv(f,j,fr)).as_rotvec()
        s.append((d_f*d_t).sum()/(d_t*d_t).sum())
    off=np.degrees((Rot.from_rotvec(b["pose_axis_angle"][15:,other].reshape(-1,3)).inv()*Rot.from_rotvec(f["pose_axis_angle"][15:,other].reshape(-1,3))).magnitude())
    acc=np.degrees(np.abs(np.diff(f["pose_axis_angle"][15:,16:22],n=2,axis=0))).mean()
    return np.mean(s),off.mean(),acc
print("%-24s %10s %14s %12s"%("设置","目标留存","其他关节偏离(度)","手臂加速度"))
print("%-24s %10s %14s %12.2f"%("基线","-","-",score(b)[2]))
for tag in ["st_x0_re_1to8_a10","st_x0_re_8only_a10","st_x0_re_1to7_a10","st_x0_keep_1to7_a10","st_x0_re_1to4_a10","st_x0_keep_1to4_a10","st_x0_re_1to8_a05","st_x0_re_8only_a05","st_x0_re_1to7_a05","st_xt_1to8_a05","st_xt_1to7_a10"]:
    p=C+"/"+tag+"/final.npy"
    if not os.path.exists(p): print(tag,"missing"); continue
    s,o,a=score(np.load(p)); print("%-24s %9.0f%% %14.2f %12.2f"%(tag,100*s,o,a))
PY
