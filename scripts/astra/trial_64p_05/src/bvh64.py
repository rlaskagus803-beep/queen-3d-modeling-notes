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
    assert d['nodes']==[{'mesh':0}] and len(d['meshes'])==len(d['meshes'][0]['primitives'])==1
    v=field(p['attributes']['POSITION'])[:,[0,2,1]].copy()
    v[:,1]*=-1;v*=cfg['unit']
    f=field(p['indices']).ravel().reshape(-1,3).astype('i4')
    c=field(p['attributes']['COLOR_0']).copy()
    return v,f,c
def read_old(key):
    return read_glb(root.parent/'output'/(key+'_00001_.glb'))
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from math import radians,sin,cos
v,f,c=read_glb(root/'output'/'fringe_42_00001_.glb')
d=np.load(root/'tmp'/'raw_components.npz')
lab=d['labels'];counts=d['counts'];main=counts.argmax()
m=lab[f[:,0]]==main
tree=BVHTree.FromPolygons(v.tolist(),f[m].tolist(),all_triangles=True)
pts=np.flatnonzero(lab!=main)
shared=np.array([tree.find_nearest(Vector(x))[3]<=np.finfo(np.float32).eps for x in v[pts]])
keys=np.unique(lab[pts[shared]])
other=pts[~np.isin(lab[pts],keys)]
print('disconnected',len(other),len(np.unique(lab[other])))
qs=[(sin(radians(i)),-cos(radians(i)),0) for i in range(0,360,45)]+[(0,0,1),(0,0,-1)]
stats={}
for i,q in enumerate(qs):
    clear=np.array([tree.ray_cast(Vector(x),Vector(q))[0] is None for x in v[other]])
    ids=other[clear]
    stats[i]=dict(visible_vertices=len(ids),visible_islands=int(len(np.unique(lab[ids]))))
    print(i,stats[i])
with (root/'qa'/'fringe_visible.json').open('x') as fp:json.dump(stats,fp,indent=2)
