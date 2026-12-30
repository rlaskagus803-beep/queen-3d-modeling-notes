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
    path=pub/'surface_G'/(key+'.npz')
    with path.open('xb') as h:np.savez(h,v=pts.reshape(-1,3).astype('f4'),f=f,c=(c.reshape(-1,3).clip(0,255)/255).astype('f4')**2.2)
    print(key,len(f),pts.reshape(-1,3).min(0),pts.reshape(-1,3).max(0))
for direction in [1,-1]:
    angle=np.linspace(-150,1440,164)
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

    path[:,1]-=np.clip((height-185)/60,0,1)*6
    axis=norm(np.gradient(path,axis=0))
    radial=norm(radial-(radial*axis).sum(1)[:,None]*axis)
    across=norm(np.cross(axis,radial))*direction
    # Lock axis, external thickness and twice-varying roll at every turn.
    turn=.27*np.sin(phi-.5)+.16*np.cos(1.8*phi+.2)
    radial,across=radial*np.cos(turn[:,None])+across*np.sin(turn[:,None]),across*np.cos(turn[:,None])-radial*np.sin(turn[:,None])
    t=np.linspace(0,2*np.pi,14,endpoint=False)
    u=np.cos(t);h=np.sin(t)
    W=np.minimum(.38*width,9.7)
    H=np.minimum(width*.336,8.1)
    H*=1+.085*np.sin(phi)
    # A rounded outer lock, with two shallow grooves through the length.
    top=H[:,None]*h[None,:]*(1-.07*np.cos(5*t-.45))[None,:]
    top+=H[:,None]*.13*u[None,:]**2
    across_pos=W[:,None]*u[None,:]
    pts=path[:,None,:]+across[:,None,:]*across_pos[:,:,None]+radial[:,None,:]*top[:,:,None]
    f=grid(len(angle),len(t))
    n=len(t);m=len(angle);ids=np.arange(n)
    last=(m-1)*n
    v=np.vstack([pts.reshape(-1,3),path[0],path[-1]])
    f=np.vstack([f,np.c_[(ids+1)%n,ids,ids*0+n*m],np.c_[last+ids,last+(ids+1)%n,ids*0+n*m+1]]).astype('i4')
    if np.mean((np.cross(v[f[:last,1]]-v[f[:last,0]],v[f[:last,2]]-v[f[:last,0]])*(v[f[:last,0]]-np.repeat(path[:-1],n,0))).sum(1))<0:f=f[:,::-1]
    normal=norm(np.cross(np.roll(pts,-1,axis=1)-np.roll(pts,1,axis=1),np.gradient(pts,axis=0)))
    if np.mean((normal*(pts-path[:,None,:])).sum(2))<0:normal=-normal
    amount=np.clip((angle-430)/(1040-430),0,1)[:,None,None]
    exterior=h[None,:]
    wave=t[None,:]+.20*np.sin(phi[:,None]*.71)
    light=np.clip(normal@[-.28,-.76,.59],-1,1)
    k=.51+.22*light+.14*exterior+.08*np.cos(3*wave+.42)+.029*np.cos(6*wave-.5)
    k+=.12*np.exp(-((u[None,:]-.54)/.18)**2)*np.maximum(0,exterior)
    k-=.15*np.clip(-exterior,0,1)
    k+=.18*np.exp(-(((angle[:,None]-63+180)%360-180)/14.)**2)
    k=np.clip(k,0,1)[:,:,None]
    goldLo=np.array([114,48,31]);goldMid=np.array([237,146,108]);goldHi=np.array([255,243,219])
    pinkLo=np.array([119,21,48]);pinkMid=np.array([240,92,136]);pinkHi=np.array([255,224,217])
    def mix(a,b,k):return a*(1-k)+b*k
    def pigment(lo,mid,hi):
        return mix(mix(lo,mid,np.clip(k*2,0,1)),hi,np.clip(k*2-1,0,1)**1.55)
    col=mix(pigment(goldLo,goldMid,goldHi),pigment(pinkLo,pinkMid,pinkHi),amount)
    col=np.vstack([col.reshape(-1,3),col[0].mean(0),col[-1].mean(0)])
    store('curl_'+str(direction),v,f,col)

# Continuous longitudinal texture on the existing curls. Seam under the roll.
T=2048;S=512
s=(np.arange(T,dtype='f4')[:,None]+.5)/T
a=(np.arange(S,dtype='f4')[None,:]+.5)/S*2*np.pi
phi=np.radians(-150+s*1590)
wave=a+.13*np.sin(phi*.51)+.046*np.sin(phi*1.47)
v=np.sin(a)
base=.51+.156*v+.069*np.cos(wave*3+.64)+.047*np.sin(6*wave-.5)
base+=.037*np.sin(wave*13+np.sin(phi))+.018*np.cos(wave*33-2*np.sin(.69*phi))
base+=.013*np.sin(wave*65+3*np.sin(.42*phi))+.009*np.cos(wave*121-3*np.sin(.77*phi))
for al,amp,wid in [(1.31,-.16,.117),(1.44,.16,.08),(.62,.14,.085),(1.87,-.22,.088),(1.79,.24,.075),(2.56,.13,.062),(2.35,-.14,.051),(3.55,-.1,.127)]:
    base+=amp*.63*np.exp(-((wave-al)/wid)**2)
ph=np.degrees(phi)
base+=.21*np.exp(-(((ph-72+13*np.cos(wave)+180)%360-180)/12.5)**2)
base+=.14*np.exp(-(((ph-115+7*np.cos(wave)+180)%360-180)/9.5)**2)
base-=.07*np.clip(-v,0,1)
base-=.09*(.5-.5*np.sin(phi))
k=np.clip(base,0,1)[:,:,None]
amount=np.clip((ph-420)/670,0,1)[:,:,None]
goldLo=np.array([119,52,28]);goldMid=np.array([218,110,77]);goldHi=np.array([255,247,230])
pinkLo=np.array([121,21,40]);pinkMid=np.array([228,69,110]);pinkHi=np.array([255,231,223])
pic=mix(pigment(goldLo,goldMid,goldHi),pigment(pinkLo,pinkMid,pinkHi),amount)
dst=pub/'surface_G'/'rolled.png';assert not dst.exists()
Image.fromarray(np.clip(pic,0,255).astype('u1')).save(dst,compress_level=2)
