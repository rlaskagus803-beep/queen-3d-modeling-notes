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

from PIL import Image
from scipy.interpolate import PchipInterpolator as pchip
source=np.asarray(Image.open(record['art']).convert('RGB')).astype(float)
def pal(x1,x2,y1,y2):
    table=source[y1:y2,x1:x2].reshape(-1,3)
    t=table[(table[:,0]>60)&(table[:,0]>table[:,1])]
    t=t[np.argsort(t@[.3,.55,.15])]
    return np.array([np.median(q,axis=0) for q in np.array_split(t,24)])
gold=pal(343,402,66,134)
pink=pal(295,355,254,297)
pub=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/assembly_72p_07/presentation/Queen_Refinement_04')
def norm(q):return q/np.maximum(1e-9,np.linalg.norm(q,axis=-1,keepdims=True))
def grid(m,n):
    i=np.arange((m-1)*n)
    j=i//n*n+((i%n+1)%n)
    return np.r_[np.c_[i,j,j+n],np.c_[j+n,i+n,i]].astype('i4')
def store(key,pts,f,c):
    path=pub/'models'/(key+'.npz')
    with path.open('xb') as h:np.savez(h,v=pts.reshape(-1,3).astype('f4'),f=f,c=(c.reshape(-1,3).clip(0,255)/255).astype('f4')**2.2)
    print(key,len(f),pts.reshape(-1,3).min(0),pts.reshape(-1,3).max(0))
for direction in [1,-1]:
    angle=np.linspace(-150,1440,193)
    phi=np.radians(angle)
    steps=[-150,-90,0,180,360,450,810,1170,1440]
    height=pchip(steps,[138,152,184,210,233,248,273.5,294,307])(angle)
    r=pchip(steps,[1,3,12.5,14,17,19.5,16.5,13.5,7])(angle)
    width=pchip(steps,[13,17,20,17,21,28,25,20,3])(angle)
    radii=[138,184,210,233,250,273,294,310]
    cx=pchip(radii,([56,57,56,62,68,76,87,96] if direction>0 else [60,60,60,68,77,89,99,107]))(height)
    cy=pchip(radii,[-22,-32,-36,-38,-44,-61,-79,-91])(height)
    radial=np.c_[np.cos(phi)*direction,-np.sin(phi),np.zeros(len(angle))]
    path=np.c_[422.6+direction*cx,cy,-height]+r[:,None]*radial
    axis=norm(np.gradient(path,axis=0))
    across=norm(np.cross(axis,radial))*direction
    t=np.linspace(0,2*np.pi,12,endpoint=False)
    u=np.cos(t);h=np.sin(t)
    outer=radial[:,None,:]*(h*np.where(h>0,4.5,2.6))[None,:,None]
    path[:,1]-=np.clip((height-185)/60,0,1)*6
    pts=path[:,None,:]+across[:,None,:]*width[:,None,None]*.42*u[None,:,None]+outer
    faces=grid(len(angle),len(t))
    if direction<0:faces=faces[:,::-1]
    nr=norm(np.cross(np.roll(pts,-1,axis=1)-np.roll(pts,1,axis=1),np.gradient(pts,axis=0)))
    sign=np.mean(np.sum(nr*(pts-path[:,None,:]),2))
    if sign<0:nr=-nr
    if sign*direction<0:faces=faces[:,::-1]
    tone=.54+.30*(nr@np.array([-.22,-.72,.66]))-.2*np.abs(u)**3
    tone+=.085*np.cos(u*6)+.06*np.cos(u*17)+.028*np.cos(u*45)
    for deg,gain in [(72,.4),(128,.22)]:
        ph=(angle[:,None]-deg+180)%360-180
        tone+=gain*np.exp(-(ph/13)**2)
    tone-=.2*np.clip((np.abs((angle[:,None]-90+180)%360-180)-60)/60,0,1)
    tone[:,h<0]=.19+.09*np.abs(u[h<0])
    ids=np.rint(tone.clip(0,1)*23).astype(int)
    amt=np.clip((angle-420)/(1040-420),0,1)[:,None,None]
    color=(1-amt)*gold[ids]+amt*pink[ids]
    color*=np.array([.94,.81,.76])+(np.array([.01,-.09,.18]))*amt
    color*=1-.22*(1-np.abs(u))[None,:,None]
    store('curl_'+str(direction),pts,faces,color)
# Fan of nine convex locks. Geometry and material interpolation are specific to this presentation.
V=[];F=[];C=[];offset=0
for a in np.linspace(-107,107,9):
    alpha=np.radians(a)
    angle=np.linspace(0.001,pi:=np.pi-.001,24)
    radial=np.linspace(0,2*np.pi,10,endpoint=False)
    t=angle[:,None]
    u=radial[None,:]
    x=48*np.cos(alpha)*np.cos(t/2)**2-15*np.sin(alpha)*np.sin(t)*np.cos(u)
    y=44*np.sin(t)*np.sin(u)
    z=55*np.sin(alpha)*np.cos(t/2)**2+16*np.cos(alpha)*np.sin(t)*np.cos(u)
    q=np.stack([x+501.6,y*.95+28,z-135.5],-1)
    nr=norm(np.cross(np.roll(q,-1,axis=1)-np.roll(q,1,axis=1),np.gradient(q,axis=0)))
    f=grid(len(angle),len(radial))
    if np.mean((nr*(q-q.mean((0,1)))).sum(2))<0:
        nr=-nr;f=f[:,::-1]
    tone=.63+.34*(nr@[-.25,-.62,.74])
    tone+=.07*np.sin(8*u)+.065*np.sin(13*u)+.035*np.sin(24*u)
    tone-=.52*np.clip((np.abs(np.cos(u))-.72)/.28,0,1)
    tone-=.22*np.clip((np.abs(2*t/pi-1)-.74)/.26,0,1)
    tone+=.36*np.exp(-((t/pi-.27)/.05)**2)+.26*np.exp(-((t/pi-.62)/.04)**2)
    ids=np.rint(tone.clip(0,1)*23).astype(int)
    V.append(q.reshape(-1,3));F.append(f+offset);C.append((gold[ids]*np.array([.92,.78,.57])).reshape(-1,3));offset+=q.shape[0]*q.shape[1]
store('updo',np.concatenate(V),np.concatenate(F),np.concatenate(C))
with (pub/'models'/'palette_source.json').open('x') as h:json.dump(dict(gold=gold.tolist(),pink=pink.tolist()),h)
