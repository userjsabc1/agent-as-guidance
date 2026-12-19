from pathlib import Path
import sys,ctypes,subprocess,json
import numpy as np,cv2,imageio_ffmpeg
root=Path('reproduction/grab_denoising')
tri=ctypes.CDLL('/tmp/hoi_tri.so').draw
ptr=ctypes.c_void_p
tri.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_int,ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
def mesh(im,z,points,faces,color):
    v=np.ascontiguousarray(points,np.float32);f=np.ascontiguousarray(faces,np.int32)
    tri(im.ctypes.data,z.ctypes.data,im.shape[1],im.shape[0],v.ctypes.data,f.ctypes.data,len(f),*color)
def label(im,txt,xy,size=.63):
    cv2.putText(im,txt,xy,cv2.FONT_HERSHEY_SIMPLEX,size,(38,49,61),1,cv2.LINE_AA)
for name in sys.argv[1:]:
    p=Path(name)
    with np.load(p) as data:
        body=data['body'];faces=data['body_faces'];obj=data['v'];f=data['f'];rot=data['rot'];trans=data['trans'];j=data['joints']
    # Front three-quarter view, aligned to initial shoulder axis. z is vertical in GRAB.
    right=j[-1,0,17]-j[-1,0,16];right[2]=0;right/=np.linalg.norm(right)
    up=np.array([0.,0.,1.]);front=np.cross(up,right)
    cam=front*.88+right*.45+up*.19;cam/=np.linalg.norm(cam)
    side=np.cross(up,cam);side/=np.linalg.norm(side)
    basis=np.stack((side,-np.cross(cam,side),cam),axis=1)
    obj_anim=obj @ rot.swapaxes(-1,-2)+trans[:,:,None,:]
    # Bound all eight stages and all frames for a single camera.
    pts=np.concatenate([j.reshape(-1,3),obj_anim[:,:,::max(1,len(obj)//100)].reshape(-1,3),body[:,:,::40].reshape(-1,3)])
    projected=pts@basis
    lo=projected[:,:2].min(0);hi=projected[:,:2].max(0)
    scale=min(880/(hi[0]-lo[0]),585/(hi[1]-lo[1]))
    off=np.r_[np.array([480,370])-(hi+lo)*.5*scale,0]
    for s in range(8):
        out=p.parent/f'step_{s+1:02d}_t{7-s}.mp4'
        proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x720','-r','20','-i','-','-an','-c:v','libx264','-threads','2','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
        for t in range(115):
            im=np.full((720,960,3),247,np.uint8);z=np.full((720,960),-np.inf,np.float32)
            mesh(im,z,(body[s,t]@basis)*scale+off,faces,(116,166,194))
            mesh(im,z,(obj_anim[s,t]@basis)*scale+off,f,(254,143,51))
            label(im,p.parent.name.replace('s10_','').replace('_',' '),(28,37),.8)
            label(im,f'DDIM {s+1}/8    t = {7-s}',(705,37),.75)
            label(im,f'{"GRAB context" if t<15 else "Generated motion"}    {t+1:03d} / 115',(28,696))
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError(out)
        cap=cv2.VideoCapture(str(out))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==115 and cap.get(cv2.CAP_PROP_FPS)==20
        cap.release()
        print(out,flush=True)
