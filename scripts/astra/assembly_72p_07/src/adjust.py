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
d=read(work/'reference.json')
extra=read(work/'measurements.json')
units=cfg['unit']
output=out/'qa'
rawBounds=np.array(read(root.parent/'ref'/'import.json')['bounds'])*units
headRecipe=read(root.parent/'head_preparation_03'/'recipe.json')
icp=read(root/'qa'/'fringe_42_icp.json')['icp'][-1]
def assemble_projection(key,verts,box):
    xa,xb,za,zb,ya,yb=box
    if key in extra['hemMeasured']:xa,xb=extra['hemMeasured'][key]
    lo=verts.min(0);hi=verts.max(0);w=hi-lo;ctr=(hi+lo)*.5
    ratio=np.array([(xb-xa)/w[0],(yb-ya)/w[1],(zb-za)/w[2]])
    center=np.array([d['center'],(ya+yb)*.5,-(za+zb)*.5])
    if key=='backhair':center[0]=d['backhairX']
    if key in ('upper','legs'):ratio[1]=ratio[0]
    if key=='boot':
        b=d['boot']
        ratio[1]=ratio[2]=b['height']/w[2];ratio[0]=ratio[2]*b['xratio']
        center[0]=d['center']+b['offset']
    if key=='glove':
        ratio[:]=ratio[2]
        center[0]=xa+ratio[2]*w[0]/2
    if key=='head':
        shift=rawBounds.mean(0)
        unit=(rawBounds[1]-rawBounds[0]).max()*headRecipe['scale']/headRecipe['image']
        shift[2]+=(headRecipe['image']/2-extra['faceEyeY'])*unit
        ratio[:]=d['chin']/((extra['faceChinY']-extra['faceEyeY'])*unit)
        mat=np.diag(ratio)
        return mat,np.array([d['headX'],0.,-d['eyeY']])-mat@shift
    if key=='fringe':
        return np.diag(icp[1]),np.array(icp[2])
    if key=='sleeve':
        start,end=np.array(extra['sleeveMeasured'])
        target0,target1=np.array(d['arm'])*[1,-1]
        t=(verts[:,2]-start[1])/(end[1]-start[1])
        delta=verts[:,0]-start[0]-t*(end[0]-start[0])
        along=target0[0]+t*(target1[0]-target0[0])
        # The section width is measured from the visible outer limits of the target sleeve.
        low,high=0.,1.
        for _ in range(35):
            scale=(low+high)/2
            if np.ptp(along+scale*delta)>xb-xa:high=scale
            else:low=scale
        wz=(target1-target0)/(end[1]-start[1])
        wz[0]-=scale*(end[0]-start[0])/(end[1]-start[1])
        mat=np.array([[scale,0,wz[0]],[0,scale,0],[0,0,wz[1]]])
        return mat,np.array([target0[0],center[1],target0[1]])-mat@np.array([start[0],ctr[1],start[1]])
    if key=='crown':
        angle=math.radians(-d['crown']['tilt'])
        cs,sn=math.cos(angle),math.sin(angle)
        ratio[1]=ratio[0]*d['crown']['depthRatio']
        mat=np.array([[1.,0,0],[0,cs,-sn],[0,sn,cs]])@np.diag(ratio)
        depth=verts@mat.T
        mat[2]*=(zb-za)/np.ptp(depth[:,2])
        depth=verts@mat.T
        return mat,center-(depth.min(0)+depth.max(0))*.5
    mat=np.diag(ratio)
    return mat,center-mat@ctr

import math
def placed(key):
    name,path,box=d['pieces'][key]
    p=out/'dense'/(key+'.glb')
    if not p.is_file():p=Path(path)
    v,f,c=read_glb(p)
    M,shift=assemble_projection(key,v,box)
    return v@M.T+shift,f,c

def wrist_frame(v,inv=False):
    s,t=np.array(d['arm'])
    u=(t-s)/np.linalg.norm(t-s)
    mat=np.array([[u[1],0,u[0]],[0,1,0],[u[0],0,-u[1]]])
    return (v-[t[0],-14,-t[1]])@mat.T if not inv else v@mat+[t[0],-14,-t[1]]
def save_glb(path,v,f,c):
    assert np.isfinite(v).all() and np.isfinite(c).all() and f.min()>=0 and f.max()<len(v) and len(v)==len(c)
    x=v[:,[0,2,1]].copy()/cfg['unit']; x[:,2]*=-1
    arrays=[np.ascontiguousarray(x,dtype='<f4'),np.ascontiguousarray(f,dtype='<u4').ravel(),np.ascontiguousarray(c,dtype='<f4')]
    data=b''.join(a.tobytes() for a in arrays)
    d={'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0}],'buffers':[{'byteLength':len(data)}],'bufferViews':[],'accessors':[],'meshes':[{'primitives':[{'attributes':{'POSITION':0,'COLOR_0':2},'indices':1,'mode':4}]}]}
    pos=0
    for i,a in enumerate(arrays):
        d['bufferViews'].append({'buffer':0,'byteOffset':pos,'byteLength':a.nbytes,'target':34963 if i==1 else 34962})
        d['accessors'].append({'bufferView':i,'componentType':5125 if i==1 else 5126,'count':len(a),'type':'SCALAR' if i==1 else 'VEC3'})
        if i==0:d['accessors'][0].update(min=a.min(0).tolist(),max=a.max(0).tolist())
        pos+=a.nbytes
    j=json.dumps(d,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
    with path.open('xb') as out:
        out.write(struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(data),len(j),b'JSON'))
        out.write(j);out.write(struct.pack('<I4s',len(data),b'BIN\0'));out.write(data)

from scipy.spatial import cKDTree
import sys
dest=Path(sys.argv[1])
dest.mkdir()
log={}
def ramp(x,a,b):
    return np.clip((x-a)/(b-a),0,1)
def midpoint(v):return (v.max(0)+v.min(0))*.5
def arm(v):
    x,y,z=v.T;h=-z;dist=np.abs(x-d['center'])
    w=ramp(dist,100,120)
    axis=np.where(x>d['center'],1,-1)
    axis=d['mirrorX']+axis*((526-d['mirrorX'])+(h-318)*(647-526)/(598-318))
    gx=np.interp(h,[322,352,395],[1,.5,.2])
    gy=np.interp(h,[262,302,352,395],[1,.6,.42,.24])
    before=v.copy()
    x+=w*(1-gx)*(axis-x)
    y+=w*(1-gy)*(-14-y)
    shift=np.linalg.norm(v-before,axis=1)
    log['arms']={'points':int((shift>0).sum()),'max':float(shift.max())}
def joinboots(v,b):
    x,y,z=v.T;h=-z
    for side in [1,-1]:
        mask=(x-d['center'])*side>0
        shoe=b.copy()
        if side<0:shoe[:,0]=2*d['mirrorX']-shoe[:,0]
        height=(d['pieces']['boot'][2][2]+d['pieces']['legs'][2][3])/2
        a=midpoint(v[mask&(np.abs(h-height)<4),:2])
        bcen=midpoint(shoe[np.abs(-shoe[:,2]-height)<4,:2])
        diff=bcen-a
        v[mask,:2]+=ramp(h[mask],862,945)[:,None]*diff
        log['boot_'+str(side)]={'measured_row':height,'delta':diff.tolist(),'centers':[a.tolist(),bcen.tolist()]}
def hands(v,b):
    v[:,0]=2*d['mirrorX']-v[:,0]
    hand=wrist_frame(v);sleeve=wrist_frame(b)
    s=sleeve[np.abs(sleeve[:,2]+18)<4,:2];m=midpoint(s)
    center=midpoint(hand[np.abs(hand[:,2]+18)<4,:2])
    offset=(m-center)*.8
    hand[:,:2]+=offset
    r=np.linalg.norm(s-m,axis=1).min()
    q=hand[:,:2]-m
    radial=np.linalg.norm(q,axis=1)
    inside=ramp(-hand[:,2],0,18)
    goal=r*.74*(1-.12*inside)
    ratio=np.minimum(1,goal/np.maximum(1e-9,radial))
    # Blend across the terminal half of the opening and back into the uncompressed hand.
    hand[:,:2]-=(q*(1-ratio)[:,None]*ramp(-hand[:,2],-18,0)[:,None])
    log['wrist']={'measured_radius':float(r),'centers':[center.tolist(),m.tolist()],'offset':offset.tolist(),'measured_inset':18,'transition':'18 px outside cuff for position test only'}
    v[:]=wrist_frame(hand,True);v[:,0]=2*d['mirrorX']-v[:,0]
def cloth(v,b,gap,label):
    def bins(q):
        x=q[:,0]-d['center'];y=q[:,1]
        theta=(np.arctan2(y,x)+np.pi)/(2*np.pi)
        z=(-q[:,2]/8).astype(int)
        return z*180+(theta*180).astype(int)%180,np.hypot(x,y)
    i,r=bins(v);j,R=bins(b)
    limit=np.full(max(i.max(),j.max())+1,np.inf)
    np.minimum.at(limit,j,R)
    limit=limit[i]-gap
    cap=(limit>0)&np.isfinite(limit)&(r>limit)
    u=v[cap,:2]-[d['center'],0]
    v[cap,:2]=[d['center'],0]+u*(limit[cap]/r[cap])[:,None]
    log[label]=dict(adjusted=int(cap.sum()),max_contraction=float((r-limit)[cap].max(initial=0)),bins=180,step=8)
def scalp(v,key):
    x,y,z=v.T
    if key=='head':
        w=ramp(y,8,33)*ramp(-z,170,130)*.16
        t,c=12,.6
    else:
        w=ramp(y,5,45)*ramp(-z,135,95)*.24
        t,c=22,.35
    v+=(np.array([420.6,20,-140])-v)*w[:,None]
    m=(y>t)&(-z>95)
    y[m]=t+c*(y[m]-t)
    log[key+'_back']={'affected':int(m.sum())}
def hair(v,b):
    origin=np.array([421,10,-112])
    def contract(v,b,threshold,distance):
        vv=v-origin;bb=b-origin
        r=np.linalg.norm(vv,axis=1)
        rb=np.linalg.norm(bb,axis=1)
        tree=cKDTree(bb/np.maximum(rb[:,None],1e-8))
        delta,j=tree.query(vv/np.maximum(r[:,None],1e-8))
        fac=np.where(threshold>0,np.minimum((rb[j]-distance)/np.maximum(r,1e-8),1),1)
        v+=vv*((fac-1)*threshold)[:,None]
        return int((fac<1).sum())
    # Restrict comparison to spatially overlapping rays from the dome's centre.
    def overlap(v,b):
        box=(v>=b.min(0))&(v<=b.max(0))
        return box.all(1)
    p=overlap(b,v)
    log['backsweep']=contract(b,v,p*ramp(b[:,1],30,8),2.6)
    p=overlap(v,b)
    log['frontsweep']=contract(v,b,p*(v[:,1]>16),6)
    ears=(-b[:,2]>=118)&(-b[:,2]<=226)&(np.abs(b[:,0]-d['backhairX'])<84)&(b[:,1]<20)
    b[ears,1]+=.85*(20-b[ears,1])
    log['ears']=int(ears.sum())
def neck(v,c):
    heights=[213,221,232,246,264]
    slices=[.9,.99,1.03,1.12,1.25]
    offsets=[0,0,1.5,3,4.5]
    n=24;pts=[];faces=[]
    for j,(h,k,step) in enumerate(zip(heights,slices,offsets)):
        for i,a in enumerate(np.arange(n)*2*np.pi/n):
            pts.append([422.6+19*k*np.cos(a),-5.5+step+17*k*np.sin(a),-h])
            if j:
                ix=j*n+i;jx=j*n+(i+1)%n
                faces.extend([(ix,jx,jx-n),(ix,jx-n,ix-n)])
    m=(-v[:,2]>=213)&(-v[:,2]<224)&(np.abs(v[:,0]-422.6)<19)
    col=np.median(c[m],axis=0)
    log['neck']=dict(points=len(pts),color=col.tolist(),source='head neck 213 to 224')
    return np.asarray(pts),np.asarray(faces),np.tile(col,(len(pts),1))
active={}
for k in d['pieces']:
    v,f,c=placed(k)
    active[k]=(v,f,c)
def arr(k):return active[k][0]
arm(arr('upper'));hands(arr('glove'),arr('sleeve'));joinboots(arr('legs'),arr('boot'))
scalp(arr('head'),'head');scalp(arr('fringe'),'fringe')
hair(arr('fringe'),arr('backhair'))
active['neck']=neck(arr('head'),active['head'][2])
for k,b,gap in [('skirt','coat',10),('legs','skirt',5),('upper','skirt',2),('upper','coat',2)]:
    cloth(arr(k),arr(b),gap,k+'_inside_'+b)
for k,(v,f,c) in active.items():
    if k=='head':
        valid=(-v[f,2]<=224).all(1)
        f=f[valid]
        ids=np.unique(f); f=np.searchsorted(ids,f)
        v,c=v[ids],c[ids]
        log['diagnosis_head_boundary']={'role':'224 lower edge for positioning only','visible_triangles':len(f)}
    save_glb(dest/(k+'.glb'),v,f,c)
with (dest/'adjustments.json').open('x',encoding='utf8') as fp:json.dump(log,fp,ensure_ascii=False,indent=2)
print(log)
