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

import bpy,hashlib
pub=out/'presentation'/'Queen_Studio_03'
bl=pub/'Queen_Studio_NoRose.blend'
gm=pub/'Queen_Studio_NoRose.glb'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
bpy.ops.wm.open_mainfile(filepath=str(bl),load_ui=False)
scene=bpy.context.scene
def stats():
    m=[o for o in bpy.context.scene.objects if o.type=='MESH']
    return dict(meshes=len(m),triangles=sum(len(ob.data.polygons) for ob in m for _ in [0])+sum(sum(len(p.vertices)-3 for p in ob.data.polygons) for ob in m if len(ob.data.polygons)<2000),materials=len(bpy.data.materials),uv_meshes=sum(int(bool(ob.data.uv_layers)) for ob in m),color_meshes=sum(int(bool(ob.data.color_attributes)) for ob in m),lights=sum(int(ob.type=='LIGHT') for ob in bpy.context.scene.objects),cameras=sum(int(ob.type=='CAMERA') for ob in bpy.context.scene.objects),images=[[im.name,im.size[:],bool(im.packed_file)] for im in bpy.data.images if im.source=='FILE'])
info={'blend':stats()}
assert info['blend']['lights']==4 and info['blend']['cameras']==1
assert len(info['blend']['images'])==9 and all(q[2] for q in info['blend']['images'])
print('blend re-opened',info['blend'],flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(gm))
info['glb']=stats()
print('glb re-opened',info['glb'],flush=True)
assert info['glb']['meshes']==info['blend']['meshes']
assert len(info['glb']['images'])==9
assert info['glb']['uv_meshes']==info['blend']['uv_meshes']
assert info['glb']['color_meshes']==info['blend']['color_meshes']
info['sha256']={f.name:digest(f) for f in [bl,gm]}
with (pub/'verification.json').open('x',encoding='utf8') as f:json.dump(info,f,indent=2,ensure_ascii=False)
