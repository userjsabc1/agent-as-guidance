import json,cv2,subprocess,imageio_ffmpeg,numpy as np
from pathlib import Path
import sys
F=Path(sys.argv[1])
cs=[cv2.VideoCapture(str(F/x)) for x in ('baseline.mp4','guided.mp4')]
proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1200x440','-r','20','-i','-','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p',str(F/'comparison.mp4')],stdin=subprocess.PIPE)
for fr in range(115):
    frames=[c.read() for c in cs];assert all(ok for ok,im in frames)
    proc.stdin.write(np.hstack([im for ok,im in frames]).tobytes())
proc.stdin.close();assert proc.wait()==0
for c in cs:c.release()
from scipy.spatial.transform import Rotation as R
baseline=np.load(F/'baseline.npy');guided=np.load(F/'final.npy')
def angle(a,b):
    return np.rad2deg((R.from_rotvec(a['pose_axis_angle'].reshape(-1,3)).inv()*R.from_rotvec(b['pose_axis_angle'].reshape(-1,3))).magnitude()).reshape(115,52)
steps=[]
assert len(list(F.glob('step_*')))==8
for p in sorted(F.glob('step_*')):
    a,b,c=[np.load(p/(x+'.npy')) for x in ['x_t','x_prime','x_guided']]
    assert a.shape==b.shape==c.shape and a.dtype==b.dtype==c.dtype
    for k in ('root_xyz','object_xyz','object_axis_angle'):
        assert np.array_equal(a[k],b[k]) and np.array_equal(a[k],c[k])
    deg=angle(a,b)
    assert np.max(np.abs(angle(a,c)-.2*deg))<.001 and np.array_equal(a[:15],c[:15])
    steps.append(dict(step=p.name,decision=json.loads((p/'decision.json').read_text()),max_candidate_deg=round(float(deg.max()),4)))
da=angle(baseline,guided)
summary={'steps':steps,'max_final_joint_rotation_change_deg':float(da.max()),'mean_final_joint_rotation_change_deg':float(da[15:].mean()),'equal_prefix':bool(np.array_equal(baseline[:15],guided[:15]))}
for typ in ('baseline','guided'):
    d=np.load(F/(typ+'_dist.npy'))
    summary[typ+'_nearest_finger_vertex_median_cm_generated_frames']=float(np.median(d[15:].min(axis=1))*100)
(F/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!='steps'}))
