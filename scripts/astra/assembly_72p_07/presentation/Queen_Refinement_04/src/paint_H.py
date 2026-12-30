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

    dx=x-422.6
    warm=fade(h,204,241);shade=fade(np.abs(dx),5,24)+.6*fade(y,-18,10)
    skin=np.stack([201+48*warm-11*shade,119+53*warm-11*shade,119+56*warm-8*shade],1)
    a=np.arctan2(y+3,x-419.7)
    d=np.abs((a+np.pi/2+np.pi)%(2*np.pi)-np.pi)
    edge=235.+21.7*np.exp(-(d/.318)**.79)+2.7*np.maximum(0,np.cos(d))
    mixed=fade(h,edge-.15,edge+1.1)
    shine=np.maximum(0,np.clip(-.47*nx-.67*ny+.51*nz,0,1))**2
    black=np.array([22,15,22])[None,:]+shine[:,None]*np.array([34,23,26])[None,:]
    dx2=np.abs(x-419.7+fade(h,257,278)*4.65)
    lines=fade(dx2,4.1,2.7)*fade(y,-14,-21)*fade(h,252,259)
    gold=np.array([155,82,20])[None,:]+(shine*.69+.40*np.exp(-((dx2-1.85)/.9)**2))[:,None]*np.array([98,107,70])[None,:]
    black+=(gold-black)*lines[:,None]
    goal=skin+(black-skin)*mixed[:,None]
    weight=np.maximum(fade(h,258,248),fade(h,281,269)*fade(dx2,16,8)*fade(y,-12,-21))
    pix+=(goal-pix)*weight[:,None]

    src[top:top+64][mask]=np.clip(np.rint(pix),0,255).astype('u1')
pad=N.distance_transform_edt(ch<0,return_indices=True,return_distances=False)
dst=stage/(k+'.png');assert not dst.exists()
Image.fromarray(src[tuple(pad)]).save(dst,compress_level=2);print(k,dst.stat().st_size)
