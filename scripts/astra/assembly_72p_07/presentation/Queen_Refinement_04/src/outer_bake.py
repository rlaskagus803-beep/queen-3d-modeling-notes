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
    return (v,f,c[:,:3],field(p['attributes']['TEXCOORD_0']).copy()) if 'TEXCOORD_0' in p['attributes'] else (v,f,c[:,:3])
def read_old(key):
    return read_glb(root.parent/'output'/(key+'_00001_.glb'))
work=root/'rose_free_fit_06'
record=json.loads((work/'reference.json').read_text(encoding='utf8'))

out=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/assembly_72p_07')
def read(path):return json.loads(path.read_text(encoding="utf8"))
plan=read(out/'plan.json')

setting=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/assembly_72p_07/presentation/Queen_Refinement_04')
pub=out/'presentation'
import numpy as np, scipy.sparse as sp 
from scipy.spatial import cKDTree 
from scipy.sparse.csgraph import connected_components as cc 
def unit(q, e): return q / np.maximum( 
    np.linalg.norm(q, axis=1, keepdims=True), e) 
def nor(v, f):                            # 점의 법선 
    q = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) 
    o = np.stack([sum(np.bincount(f[:, i], q[:, k], len(v)) 
                      for i in range(3)) for k in range(3)], 1) 
    return unit(o, 1e-12) 
def near(f, n):                           # near(f, n) @ x = 이웃 점의 평균 
    E = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]] 
    A = sp.coo_matrix((np.ones(2 * len(E), 'f4'), 
        (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr() 
    A.data[:] = 1 
    return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A 
def piece(f, n):                          # 면마다, 그 면이 든 조각의 면 수 
    lab = cc(sp.coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], 
        np.r_[f[:, 1], f[:, 2]])), (n, n)), directed=False)[1] 
    return np.bincount(lab[f[:, 0]])[lab[f[:, 0]]] 
def thicken(v, f, A, TH):                 # TH 목표 두께 
    q = nor(v, f) 
    for _ in range(4): q = .5 * q + .5 * (A @ q) 
    q = unit(q, 1e-9) 
    T = cKDTree(np.c_[v, q * 8])          # 등을 돌린 가장 가까운 점 
    d, j = T.query(np.c_[v, -q * 8], distance_upper_bound=TH + 4) 
    ok = np.isfinite(d); j = np.where(ok, j, 0) 
    t = ((v - v[j]) * q).sum(1)           # 지금 두께 
    g = np.where(ok, np.clip((TH - t) / 2, 0, TH / 2 + 2), 0) 
    for _ in range(6): g = np.maximum(.5 * g + .5 * (A @ g), .9 * g) 
    for _ in range(12): g = .5 * g + .5 * (A @ g) 
    for _ in range(6): q = .5 * q + .5 * (A @ q) 
    return v + unit(q, 1e-9) * g[:, None] 
def seen(v, f, A, keep):                  # 남길 면. keep은 쓸 방향 
    n = len(v); nr = nor(v, f); i = np.arange(80) + .5 
    ph = np.arccos(1 - 2 * i / 80); th = np.pi * (1 + 5 ** .5) * i 
    DR = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), 
                   np.cos(ph)], 1)        # 모형에서 보는 사람 쪽으로 
    S = np.concatenate([v, v[f].mean(1)]); mx = np.abs(S).max() * 1.75 
    see = np.zeros(n, bool); G = int(2 * mx / 3.2) + 2 
    for d in DR[keep(DR)]: 
        r = np.cross(d, [0, 0, 1.] if abs(d[2]) < .95 else [1., 0, 0]) 
        r = r / np.linalg.norm(r); u = np.cross(d, r) 
        a = ((S @ r + mx) / 3.2).astype(int) 
        b = ((S @ u + mx) / 3.2).astype(int) 
        z = S @ d; Z = np.full((G, G), -9e9) 
        np.maximum.at(Z, (a, b), z)       # 칸마다 가장 앞 
        see |= (z[:n] > Z[a[:n], b[:n]] - 2.6) & (nr @ d > .05) 
    q = see.astype('f4')                  # 8번 넓혔다가 6번 줄임 
    for _ in range(8): q = np.maximum(q, (A @ q > .01).astype('f4')) 
    for _ in range(6): q = np.minimum(q, (A @ q > .999).astype('f4')) 
    return q[f].min(1) > 0 
def weight(nr, A):                        # 굽은 곳일수록 큼(0.2–0.92) 
    o = nr.copy() 
    for _ in range(7): o = A @ o 
    L = np.linalg.norm(o, axis=1) 
    return np.clip(.2 + .72 * np.clip( 
        (1 - L / np.quantile(L, .9)) / .22, 0, 1), .05, .94)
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

def fitHair(vv):
    v,f,c=read_glb(out/'dense'/'backhair.glb')
    q0=read_glb(out/'fit'/'A'/'backhair.glb')[0]
    M,shift=assemble_projection('backhair',v,record['pieces']['backhair'][2])
    delta=q0-(v@M.T+shift)
    tree=cKDTree(v)
    dist,i=tree.query(vv,4,workers=2)
    w=1/(dist**2+.8);w/=w.sum(1)[:,None]
    q=vv@M.T+shift+np.einsum('ij,ijk->ik',w,delta[i])
    return q

from scipy import ndimage as N
from PIL import Image
def map_fields(x,norm,tree,mul):
    dist,i=tree.query(np.c_[x,norm*mul],4,workers=2)
    w=1/(dist**2+.8)
    w/=w.sum(1)[:,None]
    return i,w.astype('f4')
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

rev=setting/'surface_B'
def fade(x,a,b):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)
art=np.asarray(Image.open(record['art']).convert('RGB')).astype('f4')
def bake(key):
    path=rev/'low'/(key+'_uv.glb')
    v,f,c,uv=read_glb(path)
    vv,ff,cc=read_glb(setting/'dense'/(key+'.glb'))
    if key=='backhair':
        dense=fitHair(vv)
        data=np.load(setting/'models'/'repair.npz')
        fitted=fitHair(v)
    else:
        cf=read(setting/'dense'/(key+'.json'))
        fitted=v*cf['size']+cf['center']
        dense=vv*cf['size']+cf['center']
    smooth_data=nor(dense,ff)
    ntree=cKDTree(dense)
    i=ntree.query(fitted,6,workers=2)[1]
    norm=unit(smooth_data[i].mean(1),1e-8)
    if key=='backhair':
        un,ix,inv=np.unique(v,axis=0,return_index=True,return_inverse=True)
        idx=inv.reshape(-1)
        tri=idx[f]
        mesh=near(tri,len(un))
        pos=fitted[ix].copy()
        for _ in range(3):
            pos+=.38*(mesh@pos-pos)
            pos-=.32*(mesh@pos-pos)
        fitted=pos[idx]
        normal=nor(pos,tri)
        avg=norm[ix]
        if len(un)!=len(data['v']):print('split',len(un),len(data['v']))
        for _ in range(2):avg=.58*avg+.42*(mesh@avg)
        norm=unit(avg,1e-8)[idx]
    un,ix,inv=np.unique(v,axis=0,return_index=True,return_inverse=True)
    idx=inv.reshape(-1)
    tri=idx[f]
    mesh=near(tri,len(un));valid=fitted[ix].copy()
    if key=='fringe':
        for _ in range(2):valid+=.18*(mesh@valid-valid)
        fitted=valid[idx]
    avg=nor(valid,tri)
    for _ in range(2):avg=.70*avg+.30*(mesh@avg)
    norm=unit(avg,1e-8)[idx]
    with (rev/'models'/(key+'.npz')).open('xb') as fp:np.savez(fp,v=fitted,f=f,uv=uv,normal=norm.astype('f4'))
    size=4096 if key in ['backhair','fringe'] else 2048
    chartid,co=chart(f,uv,size)
    tex=np.zeros((size,size,3),'u1')
    cmap=np.clip(cc,0,1)**(1/2.2)*255
    med=nor(vv,ff)
    if key=='backhair':
        A=near(ff,len(vv))
        for _ in range(6):cmap=.54*cmap+.46*(A@cmap)
        t=np.clip((-dense[:,2]-315)/160,0,1)[:,None];t=t*t*(3-2*t)
        lum=cmap@np.array([.3,.55,.15])
        gold=np.array([222,163,119.]);pink=np.array([234,141,173.])
        clr=(1-t)*gold+t*pink
        fac=np.clip((lum-np.median(lum))/75.,-.65,.65)
        clr+=fac[:,None]*np.array([47,61,76])
        cmap=.68*clr+.32*cmap
        ridge=(med*(A@med)).sum(1)
        cmap+=(np.clip(ridge,.70,1)-.95)[:,None]*30
    tree=cKDTree(np.c_[vv,med*10])
    for top in range(0,size,64):
        ids=chartid[top:top+64];mask=ids>=0
        if not mask.any():continue
        tri=f[ids[mask]]
        b=co[top:top+64][mask];w=np.c_[1-b.sum(1),b]
        xyz=np.einsum('ij,ijk->ik',w,v[tri])
        nr=unit(np.einsum('ij,ijk->ik',w,norm[tri]),1e-8)
        idx,ww=map_fields(xyz,nr,tree,10)
        col=np.einsum('ij,ijk->ik',ww,cmap[idx])
        if key=='head':
            q=xyz*cf['size']+cf['center']
            x,y,z=q.T
            h=-z
            dx=x-422.6;dist=np.abs(dx)
            fx=420.7+dx*.965
            fy=(h-147.6)*.985+146.7
            sample=np.stack([N.map_coordinates(art[:,:,l],[fy,fx],order=1,mode='nearest') for l in range(3)],axis=1)
            skin=fade(col[:,0],115,156)*fade(col[:,1]/np.maximum(col[:,0],1),.32,.55)*fade(col[:,2]/np.maximum(col[:,0],1),.35,.60)
            col+=skin[:,None]*(col*np.array([.045,-.055,.055])+[3,1,7])
            field=fade(h,104,118)*fade(h,206,195)*fade(y,-25,-44)
            spread=np.interp(h,[108,129,138,147,156,163,180,195,207],[19,28,37,46,42,40,32,21,9])
            cover=fade(dist,spread+6,spread-1)*field
            opacity=np.interp(h,[108,124,138,156,171,183,191,201],[.25,.72,.92,.95,.45,.9,.81,.12])
            balance=sample*np.array([1,.92,.91])
            col+=(balance-col)*(cover*opacity)[:,None]
            neck=fade(h,207,218)[:,None]
            col+=(np.array([221,146,132])-col)*neck
        if key=='backhair':
            col*=np.array([.98,.91,.88])
        tex[top:top+64][mask]=np.clip(col,0,255).astype('u1')
    p=N.distance_transform_edt(chartid<0,return_indices=True,return_distances=False)
    tex=tex[tuple(p)]
    path=rev/'textures'/(key+'.png')
    assert not path.exists()
    Image.fromarray(tex).save(path,compress_level=2)
    print('transferred',key,size,len(f),path.stat().st_size)
for key in sys.argv[1:]:bake(key)

