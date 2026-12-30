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
from PIL import Image 
from scipy import ndimage as N 
from scipy.optimize import minimize 
def project(v, p):                        # 1,024 그림의 가로, 세로 
    d, k, x, y = p; w = d / (d + v[:, 1]) 
    return 512 + x + v[:, 0] * k * w, 512 + y - v[:, 2] * k * w 

import time
pub=out/'presentation'
tex=pub/'textures'
def smooth01(x):
    t=np.clip(x,0,1)
    return t*t*(3-2*t)
def cam_src(key):
    return read(out/'fit'/('glove_uncut_check.json' if key=='glove' else key+'.json'))['data']
def cameras(key,v,nr):
    results=[]
    source=cam_src(key)
    for index,(label,rec) in enumerate(source.items()):
        p=Path(source['left' if label=='right' else label]['file'])
        ref=p.with_stem(p.stem+'_2048')
        image=np.asarray(Image.open(ref).convert('RGB'))
        if label=='right':image=image[:,::-1]
        mask=N.binary_erosion(image.max(2)>10,iterations=6)
        ids=N.distance_transform_edt(~mask,return_indices=True,return_distances=False)
        image=image[tuple(ids)]
        mat=np.asarray([[[1,0,0],[0,1,0],[0,0,1]],[[0,1,0],[-1,0,0],[0,0,1]],[[-1,0,0],[0,-1,0],[0,0,1]],[[0,-1,0],[1,0,0],[0,0,1]]][index],dtype='f4')
        profile=rec['camera']
        loc=v@mat.T/1000
        u,w=project(loc,profile)
        direction=unit(np.array([0,-profile[0],0])-loc,1e-10)
        F=np.sum((nr@mat.T)*direction,axis=1)
        slope=np.clip(np.sqrt(np.maximum(1-F**2,0))/np.maximum(F,1e-7),0,5)
        visible=smooth01((F-.14)/.5)
        r=np.clip(w.astype(int),0,1023)
        s=np.clip(u.astype(int),0,1023)
        zmin=np.full((1024,1024),np.inf)
        np.minimum.at(zmin,(r,s),loc[:,1])
        zmin=N.minimum_filter(zmin,size=3)
        gap=(loc[:,1]-zmin[r,s]-.006-.003*slope)/.008
        visible*=(1-smooth01(gap))
        results.append((mat,profile,image,visible.astype('f4'),[1.5,.8,1.3,.8][index]))
    return results
def prepare(key):
    dense=out/'dense'/(key+'.glb')
    vv,ff,cc=read_glb(dense)
    nv=nor(vv,ff).astype('f4')
    src=next((out/'low').glob(key+'_studio.glb'))
    v,f,c,uv=read_glb(src)
    un,ix,inv=np.unique(v,axis=0,return_index=True,return_inverse=True)
    norms=nor(un,inv.reshape(-1)[f])[inv.reshape(-1)].astype('f4')
    cams=cameras(key,vv,nv)
    Nmul=16 if key=='coat' else 10
    tree=cKDTree(np.c_[vv,nv*Nmul])
    return vv,ff,cc,nv,src,v,f,c,uv,norms,cams,Nmul,tree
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
def run(key):
    before=time.time()
    print(key,'start',flush=True)
    vv,ff,cc,nv,src,v,f,c,uv,norms,cams,mul,tree=prepare(key)
    s=4096 if key in ['coat','skirt','boot','upper','glove','backhair'] else 2048
    at,coeff=chart(f,uv,s)
    rgb=np.zeros((s,s,3),dtype='u1')
    cc=np.clip(cc,0,1)**(1/2.2)*255
    den=0;projected=0
    for r in range(0,s,64):
        region=at[r:r+64];mask=region>=0
        if not mask.any():continue
        ids=f[region[mask]]
        b=coeff[r:r+64][mask]
        w=np.c_[1-b.sum(1),b]
        xyz=np.einsum('ij,ijk->ik',w,v[ids])
        n=unit(np.einsum('ij,ijk->ik',w,norms[ids]),1e-8)
        ii,ww=map_fields(xyz,n,tree,mul)
        base=np.einsum('ij,ijk->ik',ww,cc[ii])
        pix=np.zeros_like(base);total=np.zeros((len(xyz),1),'f4');certainty=np.zeros(len(xyz),'f4')
        for mat,cam,photo,vis,weight in cams:
            reliability=(vis[ii]*ww).sum(1)
            u,z=project(xyz@mat.T/1000,cam)
            x=(u*2).astype('i4').clip(0,2047)
            y=(z*2).astype('i4').clip(0,2047)
            sampled=photo[y,x]
            sim=np.linalg.norm(sampled-base,axis=1)/255
            strength=(.34 if weight>1 else (.4 if key=='backhair' else (.45 if key=='coat' else .2)))
            conf=np.exp(-(sim/strength)**2)
            if weight>1:conf+=smooth01((reliability-.3)/.3)*(1-conf)
            reliability*=conf
            certainty=np.maximum(certainty,reliability)
            wproj=(reliability**4*weight)[:,None]
            pix+=sampled*wproj;total+=wproj
        use=smooth01((certainty-.16)/.24)[:,None]
        result=base*(1-use)+use*pix/np.maximum(total,1e-8)
        den+=len(use)
        projected+=int((use>.5).sum())
        rgb[r:r+64][mask]=np.rint(result).clip(0,255).astype('u1')
    pad=N.distance_transform_edt(at<0,return_indices=True,return_distances=False)
    rgb=rgb[tuple(pad)]
    fpath=tex/(key+'_studio.png')
    assert not fpath.exists()
    Image.fromarray(rgb).save(fpath,compress_level=2)
    meta=dict(original=str(src),size=s,mapped_texels=den,majority_projected=projected,camera_scores=[r['score'] for r in cam_src(key).values()],elapsed=time.time()-before)
    print(key,meta,flush=True)
    with (tex/(key+'_studio.json')).open('x',encoding='utf8') as h:json.dump(meta,h,indent=2,ensure_ascii=False)
for key in sys.argv[1:]:run(key)
