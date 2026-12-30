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

def unit(a):return a/np.maximum(1e-10,np.linalg.norm(a,axis=-1,keepdims=True))
def fade(x,a,b):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)
def write(k,**data):
    with (stage/(k+'.npz')).open('xb') as fd:np.savez(fd,**data)
    print(k,len(data['v']),len(data['f']))
def bridge(inds,angles):
    F=[]
    for r in range(len(inds)-1):
        a,b=angles[r:r+2]
        A,B=inds[r:r+2]
        i=j=-1
        while i+1<len(a) or j+1<len(b):
            if j+1==len(b) or (i+1<len(a) and a[i+1]<b[j+1]):
                F.append((A[i],B[j],A[i+1]))
                i+=1
            else:
                F.append((A[i],B[j],B[j+1]))
                j+=1
    return np.asarray(F,dtype='i4')
def vnrm(v,f):
    n=np.zeros_like(v)
    a,b,c=v[f].transpose(1,0,2)
    c=np.cross(b-a,c-a)
    np.add.at(n,f.ravel(),np.repeat(c,3,axis=0))
    return unit(n)
def loopfill(loops):
    ids=[];angs=[];vs=[]
    for i,(ang,p) in enumerate(loops):
        ang=ang%(2*np.pi);ix=np.argsort(ang)
        ids.append(np.arange(len(p))+sum(map(len,vs)));angs.append(ang[ix]);vs.append(p[ix])
    return np.vstack(vs),bridge(ids,angs),ids
def strip_unused(v,f,uv,n):
    keep,ii=np.unique(f,return_inverse=True)
    return v[keep],ii.reshape(-1,3),uv[keep],n[keep]

from collections import Counter,defaultdict
from scipy.sparse import coo_matrix
v,f,u,n=loadmesh('legs')
p,ii=np.unique(v,axis=0,return_inverse=True);ii=ii.reshape(-1)
e=ii[f][:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
e=np.unique(np.vstack([e,e[:,::-1]]),axis=0)
w=1./np.maximum(np.linalg.norm(p[e[:,0]]-p[e[:,1]],axis=1),2)
A=coo_matrix((w,e.T),shape=(len(p),len(p))).tocsr()
A=A.multiply(1/np.array(A.sum(1))).tocsr()
h=-p[:,2];weight=fade(h,769,692)*fade(h,512,551)
r=p.copy()
for j in range(6):
    r+=.54*weight[:,None]*(A@r-r)
    r-=.18*weight[:,None]*(A@r-r)
# Retain upper-leg volume where smoothing would overly shrink the sides.
r[:,0]+=.025*(r[:,0]-414.6)*weight
r[:,1]+=.038*(r[:,1]+46)*weight
vn=vnrm(r,ii[f]);sn=np.zeros_like(p)
np.add.at(sn,ii,n);sn=unit(sn)
print('normals',np.mean((vn*sn).sum(1)))
if np.mean((vn*sn).sum(1))<0:vn=-vn
vn=unit(.45*vn+.55*(A@vn))
n=unit(n+(vn[ii]-n)*weight[ii,None]);v=r[ii]
write('legs',v=v,f=f,normal=n,uv=u)
# Fit the lower corset along the actual depths of lacing and sash.
w=np.linspace(-1,1,18)
heights=[451,461,467,471,476,479,484,488,492,497,501,505,513]
front=[-79,-88,-92,-96,-98,-97,-99,-101,-101.8,-104,-106,-106,-104]
shade=[.37,.86,.94,.65,.70,.9,.84,1.12,.94,.76,.97,.87,.67]
pos=[];colors=[]
for j,(h,y) in enumerate(zip(heights,front)):
    for t in w:
        x=415.+t*(48+4*(h-451)/62)
        pos.append([x,y+10*t*t,-h+np.sin(t*3.42+j*.4)*.9])
        colors.append(np.array([171,26,44])*shade[j]*(.84+.16*np.cos(t*2.95)))
pos=np.array(pos);colors=np.array(colors)
width=len(w);m=len(heights)
f=[]
def two(i,j,k,l):f.extend([[i,j,k],[k,l,i]])
for j in range(m-1):
 for i in range(width-1):
    a=i+j*width
    two(a,a+width,a+width+1,a+1)
count=len(pos)
boundary=[*range(width),*range(2*width-1,count,width),*range(count-2,count-width-1,-1),*range(count-2*width,0,-width)]
f+=list((np.asarray(f)[:,::-1]+count).tolist())
for i,j in zip(boundary,np.roll(boundary,-1)):two(i,j,j+count,i+count)
v=np.vstack([pos,pos+[0,6,0]]);f=np.asarray(f)
print("band",len(boundary),len(set(boundary)))
write("waist",v=v,f=f,c=(np.vstack([colors,.68*colors])/255.)**2.2,normal=vnrm(v,f))
# Perimeter patches for tread holes and a recessed annulus at the shaft.
def cuts(k):
    v,f,u,n=loadmesh(k)
    p,ii=np.unique(v,axis=0,return_inverse=True);ii=ii.reshape(-1)
    e=ii[f][:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    en=np.sort(e,axis=1)
    _,idx,ct=np.unique(en,axis=0,return_index=True,return_counts=True)
    edges=[tuple(x) for x in e[idx[ct==1],::-1]]
    g=defaultdict(list)
    for a,b in edges:g[a].append(b)
    loops=[]
    while any(map(len,g.values())):
        a=next(x for x in g if g[x]);arr=[a]
        while g[a]:
            a=g[a].pop()
            if a in arr:
                start=arr.index(a);loops.append(np.array(arr[start:]));arr=arr[:start+1]
                if len(arr)==1:break
            else:arr.append(a)
    print(k,'loops',[(len(q),np.round(-p[q].mean(0)[2])) for q in loops])
    V=[];F=[];C=[]
    for q in loops:
        n=len(q)
        if n<3:continue
        pts=p[q];h=-pts.mean(0)[2]
        base=np.array([41,28,31]) if k=='boot' else np.array([125,22,34])
        if h>1190 and k=='boot':base=np.array([46,37,43])
        i=np.arange(n)+len(V);j=np.roll(i,-1)
        V.extend(pts);C.extend([base]*n)
        if n>100:
            center=np.array([461.3,-48.,-973])
            theta=np.arctan2(pts[:,1]+48.,pts[:,0]-461.3)
            inner=np.c_[26.0*np.cos(theta),26.0*np.sin(theta),np.zeros(n)]+center
            V.extend(inner);C.extend([np.array([31,21,24])]*n)
            F.extend(np.vstack([np.c_[i,j,j+n],np.c_[j+n,i+n,i]]))
            V.append(center+[0,0,-15]);C.append(base)
            F.extend(np.c_[i+n,j+n,i*0+len(V)-1])
        elif n==3:F.append(i)
        else:
            center=pts.mean(0)
            V.append(center);C.append(base)
            F.extend(np.c_[i,j,i*0+len(V)-1])
    V=np.array(V);F=np.asarray(F)
    write(k+'_patch',v=V,f=F,c=(np.asarray(C)/255.)**2.2,normal=vnrm(V,F))
for k in ['boot','skirt']:cuts(k)
