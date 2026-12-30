import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import sys,json,struct
import numpy as np
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/trial_64p_05')
cfg=json.loads((root/'settings.json').read_text())
def read_glb(src):
    with src.open('rb') as rd:
        magic,ver,size=struct.unpack('<4sII',rd.read(12));assert magic==b'glTF' and ver==2 and size==src.stat().st_size
        n,tag=struct.unpack('<I4s',rd.read(8));assert tag==b'JSON'
        d=json.loads(rd.read(n))
        n,tag=struct.unpack('<I4s',rd.read(8));assert tag==b'BIN\0'
        raw=rd.read(n)
    def field(i):
        a=d['accessors'][i]
        b=d['bufferViews'][a['bufferView']]
        dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        channels={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        st=b.get('byteStride',channels*dtype.itemsize)
        return np.ndarray((a['count'],channels),dtype=dtype,buffer=raw,offset=b.get('byteOffset',0)+a.get('byteOffset',0),strides=(st,dtype.itemsize))
    p=d['meshes'][0]['primitives'][0]
    assert d['nodes'][0]['mesh']==0 and len(d['meshes'])==len(d['meshes'][0]['primitives'])==1
    v=field(p['attributes']['POSITION'])[:,[0,2,1]].copy()
    v[:,1]*=-1;v*=cfg['unit']
    f=field(p['indices']).ravel().reshape(-1,3).astype('i4')
    c=field(p['attributes']['COLOR_0']).copy()
    typ=d['accessors'][p['attributes']['COLOR_0']]['componentType']
    if typ==5123:c=c.astype('f4')/65535
    if typ==5121:c=c.astype('f4')/255
    return v,f,c[:,:3]
def read_old(key):
    return read_glb(root.parent/'output'/(key+'_00001_.glb'))
work=root/'rose_free_fit_06'
record=json.loads((work/'reference.json').read_text(encoding='utf8'))

out=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/assembly_72p_07')
def read(path):return json.loads(path.read_text(encoding="utf8"))
plan=read(out/'plan.json')

setting=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/assembly_72p_07/presentation/Queen_Refinement_04')
pub=out/'presentation'

rev=setting/'surface_B'
patch={'backhair':(3.,7.),'head':(3.,6.),'fringe':(3.,6.)}

from PIL import Image
from scipy import ndimage as N
fullD=setting/'Queen_150k_D'
stage=setting/'surface_E'
def base_model(key):
    q=np.load((rev if key=='head' else pub)/'models'/(key+'.npz'))
    v,f,uv,norm=[q[n] for n in ['v','f','uv','normal']]
    if key=='upper':
        mix=np.clip((252+v[:,2])/(252-221),0,1)
        v[:,0]+=mix*(422.6+(v[:,0]-414.6)*.69-v[:,0])
        v[:,1]+=mix*(-5.5+(v[:,1]-1)*.61-v[:,1])
        # Hide the upper opening entirely within the jaw, tapering to the actual collar.
        t=np.clip((234+v[:,2])/14,0,1)
        v[:,2]+=t*6.8
        v[:,0]+=t*.12*(422.6-v[:,0])
        v[:,1]-=t*3.6
        norm[t>0]=norm[t>0]*np.array([1.,1.,.62])
        norm[t>0]/=np.maximum(1e-7,np.linalg.norm(norm[t>0],axis=1,keepdims=True))
    if key=='head':
        t=np.clip((-v[:,2]-213)/10,0,1)
        v[:,0]+=.16*t*(422.6-v[:,0])
        v[:,1]+=.24*t*(-5.5-v[:,1])
    return v,f,uv,norm

prev=setting/'surface_G';stage=setting/'surface_H'
def loadmesh(k):
    q=np.load((prev if k in ('upper','head') else pub/'models')/(k+'.npz')) if k not in ['upper','head'] else np.load(prev/(k+'.npz'))
    return (q[j].copy() for j in ['v','f','uv','normal'])
def sec(v,f,h):
    a,b,c=v[f].transpose((1,0,2))
    tri=np.concatenate([np.stack([a,b],1),np.stack([a,c],1),np.stack([b,c],1)],0)
    g=tri[(tri[:,0,2]>-h)^(tri[:,1,2]>-h)]
    a,b=g.transpose((1,0,2))
    q=a+(-h-a[:,2])[:,None]/(b[:,2]-a[:,2])[:,None]*(b-a)
    return np.unique(np.round(q[:,:2],4),axis=0)
def chart(f,u,s):
    q=u[f]*s-.5
    chartid=np.full((s,s),-1,dtype='i4')
    coeff=np.zeros((s,s,2),dtype='f4')
    amin=np.ceil(q.min(1)).astype('i4').clip(0,s-1)
    amax=np.floor(q.max(1)).astype('i4').clip(0,s-1)
    for i,(a,b,c) in enumerate(q):
        x0,y0=amin[i]
        x1,y1=amax[i]
        if x1<x0 or y1<y0:continue
        dx,dy=b-a;ex,ey=c-a
        det=dx*ey-dy*ex
        if det==0:continue
        y,x=np.ogrid[y0:y1+1,x0:x1+1]
        s1=((x-a[0])*ey-(y-a[1])*ex)/det
        s2=((y-a[1])*dx-(x-a[0])*dy)/det
        ok=(s1>=0)&(s2>=0)&(s1+s2<=1)
        chartid[y0:y1+1,x0:x1+1][ok]=i
        coeff[y0:y1+1,x0:x1+1,0][ok]=s1[ok]
        coeff[y0:y1+1,x0:x1+1,1][ok]=s2[ok]
    return chartid,coeff

def fade(x,a,b):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)

k=sys.argv[1]
p=stage/(k+'.npz')
q=np.load(p if p.exists() else pub/'models'/(k+'.npz'))
v,f,u,n=[q[a] for a in ['v','f','uv','normal']]
old=(prev/'upper.png' if k=='upper' else setting/'textures'/(k+'_studio.png'))
src=np.asarray(Image.open(old).convert('RGB')).copy()
S=len(src);ch,co=chart(f,u,S)
for top in range(0,S,64):
    ix=ch[top:top+64];mask=ix>=0
    if not mask.any():continue
    tri=f[ix[mask]];b=co[top:top+64][mask]
    xyz=np.einsum('ij,ijk->ik',np.c_[1-b.sum(1),b],v[tri]);x,y,z=xyz.T;h=-z
    nor=np.einsum('ij,ijk->ik',np.c_[1-b.sum(1),b],n[tri]);nx,ny,nz=nor.T
    pix=src[top:top+64][mask].astype('f4')

    if k=='legs':
        dx=np.abs(x-414.6)
        back=fade(y,-63,-18)
        depth=1-.17*fade(dx,61,110)
        line=690-90*np.clip(dx/96.,0,1)**.85+back*11*np.sin(np.clip(dx/92,0,1)*np.pi)
        belt=564+9*fade(y,-60,-98)-9*fade(dx,0,77)
        # Map opaque cloth onto the measured hip silhouette and inner thigh curve.
        cover=fade(h,belt-1,belt+.8)*fade(h,line+.8,line-.8)
        edge=fade(np.abs(h-line),6,2)+fade(np.abs(h-belt),8,1)
        shade=.58+np.maximum(-.38*nx-.59*ny+.71*nz,0)**2*.52+.12*fade(y,-70,-22)
        spec=.43*np.exp(-((h-(belt+6))/1.8)**2)+.32*np.exp(-((h-(line-5))/1.8)**2)
        cloth=np.array([34,29,36])[None,:]*shade[:,None]+spec[:,None]*[43,38,42]-edge[:,None]*[5,4,3]
        clean=np.array([238,150,159])[None,:]+np.clip((pix.mean(1)-175)*.26,-12,19)[:,None]*[.48,.79,.76]
        knee=np.exp(-((h-880.)/32.)**2)*fade(y,-22,-76)
        clean+=knee[:,None]*np.array([2.,-10,-7])
        pix+=(clean-pix)*.978
        pix+=(cloth-pix)*cover[:,None]
    elif k=='boot':
        sole=fade(h,1193,1208)*fade(-nz,.08,.70)
        goal=np.array([46,36,41])[None,:]+np.clip(pix.mean(1)-21,-18,40)[:,None]*[.53,.51,.52]
        pix+=(goal-pix)*sole[:,None]
    else:
        radius=np.maximum(1,np.hypot(x-414.6,y+41))
        facing=-((x-414.6)*nx+(y+41)*ny)/radius
        cloth=fade(facing,.02,.58)*fade(h,535,590)
        lining=np.array([117,17,37])[None,:]+np.clip(pix.mean(1)-55,-44,60)[:,None]*[.59,.12,.27]
        pix+=(lining-pix)*cloth[:,None]*.86

    src[top:top+64][mask]=np.clip(np.rint(pix),0,255).astype('u1')
pad=N.distance_transform_edt(ch<0,return_indices=True,return_distances=False)
dst=stage/'leg_refined.png';assert not dst.exists()
Image.fromarray(src[tuple(pad)]).save(dst,compress_level=2);print(k,dst.stat().st_size)
