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

from collections import Counter,defaultdict
def plane(k,h,sl):
    v,f,uv,n=loadmesh(k)
    dist=(-v[:,2]+sl*v[:,1]-h)*(1 if k=='head' else -1)
    vi=v.astype(float);vu=uv.astype(float);vn=n.astype(float)
    flag=dist[f]>=0
    keep=f[~flag.any(1)].tolist()
    V=list(vi);U=list(vu);N=list(vn);cache={};linked=[]
    for tri in f[flag.any(1)&~flag.all(1)]:
        poly=[];pts=[]
        for ia,ib in zip(tri,np.roll(tri,-1)):
            if dist[ia]<0:poly.append(ia)
            if (dist[ia]<0)!=(dist[ib]<0):
                i,j=sorted([ia,ib]);kij=(i,j)
                if kij not in cache:
                    t=float(dist[i])/(float(dist[i])-float(dist[j]))
                    cache[kij]=len(V)
                    # weld UV seams geometrically using a consistent grid within 1e-4 source unit
                    V.append(np.round(v[i].astype(float)+t*(v[j].astype(float)-v[i]),4))
                    U.append(vu[i]+t*(vu[j]-vu[i]));N.append(vn[i]+t*(vn[j]-vn[i]))
                poly.append(cache[kij]);pts.append(cache[kij])
        for i in range(1,len(poly)-1):keep.append([poly[0],poly[i],poly[i+1]])
        linked.append(pts)
    v=np.array(V);uv=np.array(U);n=np.array(N);f=np.array(keep)
    ids=np.array(linked)
    g=defaultdict(list);back=defaultdict(set)
    for ia,ib in ids:
        a,b=tuple(v[ia]),tuple(v[ib])
        g[a].append(b);g[b].append(a)
        back[a].add(ia);back[b].add(ib)
    assert all(len(lst)==2 for lst in g.values())
    loops=[]
    while g:
        p=next(iter(g));q=g[p][0];loop=[p]
        while q!=loop[0]:
            op=p;p=q;loop.append(p)
            q=next(pt for pt in g[p] if pt!=op)
        for pt in loop:del g[pt]
        loops.append(np.array(loop))
    return v,f,uv,n,loops,back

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

stage.mkdir(exist_ok=True)
A=plane('head',206.2,.27)
B=plane('upper',230.17,0)
U=A[4][0];L=B[4][0]
au=np.arctan2(U[:,1]+2,U[:,0]-422)
al=np.arctan2(L[:,1]+4,L[:,0]-420)
a=np.linspace(0,2*np.pi,48,endpoint=False);x=np.cos(a);y=np.sin(a)
rings=[(au,U)]
for h,cx,cy,rx,ry,tilt in [(210.8,422.4,-1.15,20.7,20.6,5.1),(214.5,422.1,-2.,20.0,20.4,3.8),(218,421.7,-3.,20.0,20.4,2.),(222,421,-3.7,20.65,20.8,.95),(226.6,420.4,-4.2,22.3,21.75,.3)]:
    rings.append((a,np.stack([cx+rx*x,cy+ry*y,-h+tilt*y],1)))
rings.append((al,L))
v,f,ids=loopfill(rings)
n=vnrm(v,f)
print('normal',np.mean((n*(v-[421,-2,-221])*[1.,1.,0]).sum(1)))
def join(data,k,sub):
    p,tri,uv,g,loops,rev=data
    for idx in sub:
        pt=tuple(v[idx]);ls=list(rev[pt])
        mix=unit((n[idx]+g[ls].mean(0))[None,:])[0]
        n[idx]=mix;g[ls]=mix
    p,tri,uv,g=strip_unused(p,tri,uv,g)
    write(k,v=p,f=tri,uv=uv,normal=g)
join(A,'head',ids[0]);join(B,'upper',ids[-1])
x,y,z=v.T
h=-z;dx=x-422.6;warm=fade(h,204,241)
shade=fade(np.abs(dx),5,24)+.6*fade(y,-18,10)
col=np.stack([201+48*warm-11*shade,119+53*warm-11*shade,119+56*warm-8*shade],1)
write('neck',v=v,f=f,normal=n,c=(col/255.)**2.2)
P,F,UV,N=B[0:4]
p=(P[F]-[419.7,-3.,0])
# A continuous raised band follows the measured torso at the same azimuth and height.
def radius(theta,h):
    ct=np.cos(theta);st=np.sin(theta)
    a,b,c=tr.transpose(1,0,2)
    e=b-a;g=c-a
    direction=np.array([ct,st,0.])
    hvec=np.cross(direction,g);dot=np.sum(e*hvec,axis=1)
    inv=np.divide(1.,dot,out=np.zeros_like(dot),where=np.abs(dot)>1.e-8)
    s=np.array([0.,0.,-h])-a
    u=np.sum(s*hvec,axis=1)*inv
    q=np.cross(s,e)
    vv=(q@direction)*inv;t=np.sum(g*q,axis=1)*inv
    valid=(u>=0)&(vv>=0)&(u+vv<=1)&(t<45)&(t>8)
    return t[valid].max() if valid.any() else 0.
tr=p[(p[:,:,2].max(1)>-277)&(p[:,:,2].min(1)<-230)]
a=np.linspace(0,np.pi*2,72,endpoint=False)
d=np.abs((a+np.pi/2+np.pi)%(2*np.pi)-np.pi)
h0=233.0+21.7*np.exp(-(d/.318)**.79)+2.7*np.maximum(0,np.cos(d))
X=np.cos(a);Y=np.sin(a)
loops=[]
from scipy.ndimage import gaussian_filter1d
for dh,offset in [(0,-1.4),(-.4,.65),(.6,1.3),(3.28,1.58),(4.0,.5),(4.45,-1.65)]:
    h=h0+dh
    r=np.array([radius(q,k) for q,k in zip(a,h)])
    print(dh,'lost',sum(r==0))
    valid=r>0;r=np.interp(a,a[valid],r[valid],period=2*np.pi)
    sm=gaussian_filter1d(r,1.1,mode='wrap')
    r=.75*sm+.25*r+offset
    loops.append((a,np.stack([419.7+r*X,-3.+r*Y,-h],1)))
v,f,ids=loopfill(loops)
f=np.vstack([f,bridge([ids[-1],ids[0]],[a,a])])
n=vnrm(v,f)
cols=np.repeat(np.array([[97,42,14],[175,98,32],[250,177,76],[214,134,38],[148,74,12],[91,43,7]]),len(a),axis=0)
write('trim',v=v,f=f,normal=n,c=(cols/255.)**2.2)
