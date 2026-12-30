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

import bpy,time
def run(key):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    v,f,c=read_glb(out/'dense'/(key+'.glb'))
    weights=np.load(out/'dense'/(key+'_weights.npy'))
    assert len(weights)==len(v)
    target=plan['parts'][key][2]
    mesh=bpy.data.meshes.new(key)
    ob=bpy.data.objects.new(key,mesh)
    bpy.context.scene.collection.objects.link(ob)
    ob.select_set(True);bpy.context.view_layer.objects.active=ob
    mesh.vertices.add(len(v));mesh.vertices.foreach_set('co',(v*.01).astype('f4').ravel())
    mesh.loops.add(f.size);mesh.loops.foreach_set('vertex_index',f.ravel())
    mesh.polygons.add(len(f));mesh.polygons.foreach_set('loop_start',np.arange(len(f),dtype='i4')*3)
    mesh.update(calc_edges=True)
    color=mesh.color_attributes.new('Color','FLOAT_COLOR','POINT')
    color.data.foreach_set('color',np.c_[c,np.ones(len(c))].astype('f4').ravel())
    vg=ob.vertex_groups.new(name='curvature')
    for i,w in enumerate(weights):vg.add([i],float(w),'REPLACE')
    mod=ob.modifiers.new('Weighted Collapse','DECIMATE')
    mod.decimate_type='COLLAPSE'
    mod.ratio=target/len(f)
    mod.use_collapse_triangulate=True
    mod.vertex_group=vg.name
    mod.invert_vertex_group=True
    mod.vertex_group_factor=.01
    print(key,'start',len(mesh.polygons),target,'factor',mod.vertex_group_factor,flush=True)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    mesh=ob.data
    before=len(mesh.polygons)
    faces=np.array([tuple(sorted(p.vertices)) for p in mesh.polygons])
    dup=len(faces)-len(np.unique(faces,axis=0))
    changed=mesh.validate(verbose=True)
    mesh.update()
    stats=dict(key=key,target=target,original=len(f),collapsed=before,changed=changed,duplicate_triangles=dup,validated=len(mesh.polygons))
    print(stats,flush=True)
    if before-len(mesh.polygons)!=dup or mesh.validate(verbose=True):raise ValueError(stats)
    pts=np.empty((len(mesh.vertices),3),'f4');tri=np.empty((len(mesh.polygons),3),'i4');rgb=np.empty((len(mesh.vertices),4),'f4')
    mesh.vertices.foreach_get('co',pts.ravel());mesh.loops.foreach_get('vertex_index',tri.ravel())
    mesh.color_attributes['Color'].data.foreach_get('color',rgb.ravel())
    save_glb(out/'low'/(key+'.glb'),pts/.01,tri,rgb[:,:3])
    with (out/'qa'/(key+'_collapse.json')).open('x',encoding='utf8') as ff:json.dump(stats,ff,indent=2)
for key in sys.argv[sys.argv.index('--')+1:]:run(key)
