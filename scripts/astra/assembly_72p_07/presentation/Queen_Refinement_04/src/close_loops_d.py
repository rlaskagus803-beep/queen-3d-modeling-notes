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

v,f,c=read_glb(setting/'low'/'backhair.glb')
E=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
e,ix,n=np.unique(np.sort(E,axis=1),axis=0,return_inverse=True,return_counts=True)
nt=n[ix].reshape(3,-1).T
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

from collections import defaultdict
stats=dict(before=len(f),border_count=int((n==1).sum()),nonmanifold=int((n>2).sum()))
drop=((nt==1).sum(1)==2)&(nt.max(1)==3)
f=f[~drop]
E=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
e,ix,n=np.unique(np.sort(E,axis=1),axis=0,return_inverse=True,return_counts=True)
bd=E[n[ix]==1][:,::-1]
source=set(map(tuple,bd.tolist()))
edges={tuple(sorted(p)) for p in source}
patch=[]
while edges:
    a,b=min(edges)
    def trace(start,path):
        for q,r in sorted(edges):
            if r==path[-1]: q,r=r,q
            if q!=path[-1] or r in path[1:]:continue
            if r==start and len(path)==2:continue
            if r==start:return path
            result=trace(start,path+[r])
            if result:return result
    loop=trace(a,[a,b])
    assert loop and len(loop) in [3,4],(a,b,loop)
    if sum(int((u,w) in source) for u,w in zip(loop,loop[1:]+loop[:1]))<len(loop)/2:loop=loop[::-1]
    for u,w in zip(loop,loop[1:]+loop[:1]):edges.remove(tuple(sorted((u,w))))
    if len(loop)==4 and any(set([loop[0],loop[2]])==set(edge) for edge in e):
        loop=loop[1:]+loop[:1]
    for j in range(1,len(loop)-1):patch.append([loop[0],loop[j],loop[j+1]])
f=np.r_[f,patch]
E=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
e,ix,n=np.unique(np.sort(E,axis=1),axis=0,return_inverse=True,return_counts=True)
stats.update(removed=int(drop.sum()),patched=len(patch),after=len(f),final_borders=int((n==1).sum()),final_nonmanifold=int((n>2).sum()),duplicates=int(len(f)-len(np.unique(np.sort(f,1),axis=0))))
print(stats)
assert np.all(n==2) and stats['duplicates']==0
save_glb(setting/'low'/'hair_shell.glb',v,f,c)
with (setting/'qa'/'patch.json').open('x') as g:json.dump(stats,g,indent=2)
