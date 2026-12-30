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
from scipy import ndimage as N
def dt(m, r):                             # 켜진 칸까지의 거리(칸 단위, r칸까지)
    d = np.where(m, 0, 1e6).astype('f4')
    for ax in range(3):
        b = d.copy()
        for k in range(1, r + 1):
            s0 = [slice(None)] * 3; s1 = [slice(None)] * 3
            s0[ax] = slice(k, None); s1[ax] = slice(None, -k)
            np.minimum(b[tuple(s0)], d[tuple(s1)] + k * k, out=b[tuple(s0)])
            np.minimum(b[tuple(s1)], d[tuple(s0)] + k * k, out=b[tuple(s1)])
        d = b
    return np.sqrt(np.minimum(d, 1e4))
def solid(v, f, h, t):                    # v 점(×1000), f 삼각형, h 칸, t 두께
    p = np.concatenate([v[np.unique(f)]] + [
        v[f].transpose(0, 2, 1) @ np.array(w) for w in
        ((1/3, 1/3, 1/3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6))]).astype('f4')
    lo = p.min(0) - 14
    G = np.ceil((p.max(0) + 14 - lo) / h).astype(int)
    O = np.zeros(G, bool)
    O[tuple(((p - lo) / h).astype(int).T)] = True
    r = int(np.ceil(t / h)) + 2
    wall = dt(O, r) <= t / h
    free = ~wall
    lab, _ = N.label(free)                # 여섯 방향으로 이어진 빈칸
    ids = np.unique(np.concatenate([
        lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(),
        lab[:, -1].ravel(), lab[..., 0].ravel(), lab[..., -1].ravel()]))
    out = np.isin(lab, ids[ids > 0])      # 바깥 공기
    S = dt(out, r) - t / h                # 0인 곳이 새 겉면
    return S,lo

for key in sys.argv[1:]:
    h,t=patch[key]
    v,f,c=read_glb(setting/'dense'/(key+'.glb'))
    S,lo=solid(v,f,h,t)
    if key=='head':
        # Constrain hollow neck exit to retain the actual external face only on the display duplicate.
        pass
    print(key,S.shape,flush=True)
    with (rev/'tmp'/(key+'_level.npz')).open('xb') as fp:np.savez(fp,S=S,lo=lo)
