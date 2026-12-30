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

import bpy
pub=out/'presentation'/'Queen_Studio_03'
def info():
    table={}
    for obj in bpy.context.scene.objects:
        if obj.type=='MESH':
            mesh=obj.data
            count=len(mesh.loop_triangles)
            table[obj.name]=count
    return table
bpy.ops.wm.open_mainfile(filepath=str(pub/'Queen_Studio_NoRose.blend'),load_ui=False)
before=info()
with (pub/'Queen_Studio_NoRose.glb').open('rb') as f:
    f.seek(12);n,code=struct.unpack('<I4s',f.read(8));d=json.loads(f.read(n))
    n,code=struct.unpack('<I4s',f.read(8));raw=f.read(n)
indices={}
infile={}
def field(i):
    a=d['accessors'][i];b=d['bufferViews'][a['bufferView']]
    dt=np.dtype({5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]);nc={'SCALAR':1,'VEC3':3}[a['type']]
    return np.ndarray((a['count'],nc),dtype=dt,buffer=raw,offset=a.get('byteOffset',0)+b.get('byteOffset',0),strides=(b.get('byteStride',nc*dt.itemsize),dt.itemsize))
for node in d['nodes']:
    if 'mesh' not in node:continue
    mesh=d['meshes'][node['mesh']];name=node['name'];infile[name]=0
    for p in mesh['primitives']:
        ids=field(p['indices']).reshape(-1,3)
        v=field(p['attributes']['POSITION'])
        n=len(ids);dups=n-len(np.unique(np.sort(ids,1),axis=0))
        zero=int(np.any(np.diff(np.sort(ids,1),axis=1)==0,axis=1).sum())
        if dups+zero:indices[name]=[dups,zero]
        infile[name]+=n
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(pub/'Queen_Studio_NoRose.glb'))
after=info()
delta={k:[before[k],infile.get(k),after.get(k)] for k in before if not before[k]==infile.get(k)==after.get(k)}
notes=dict(blend=sum(before.values()),glb_stored=sum(infile.values()),glb_imported=sum(after.values()),diff=delta,duplicate_or_degenerate=indices)
print(notes,flush=True)
with (pub/'triangle_audit.json').open('x',encoding='utf8') as g:json.dump(notes,g,indent=2)
