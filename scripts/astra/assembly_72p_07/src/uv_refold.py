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

import bpy,bmesh
from pathlib import Path
def uvstats(mesh):
    uv=np.empty((len(mesh.loops),2),dtype='f4')
    mesh.uv_layers.active.data.foreach_get('uv',uv.ravel())
    arr=uv.reshape(-1,3,2).astype('f8')
    du=arr[:,1]-arr[:,0];dv=arr[:,2]-arr[:,0]
    a=np.abs(du[:,0]*dv[:,1]-du[:,1]*dv[:,0])/2
    return arr,int((a==0).sum()),float(a.sum())
def find(mesh):
    arr,zeros,area=uvstats(mesh)
    lo=arr.min(1);hi=arr.max(1)
    edges=arr-np.roll(arr,1,axis=1)
    n=np.stack([edges[:,:,1],-edges[:,:,0]],axis=2)
    order=lo[:,0].argsort()
    pairs=[]; active=[]
    for i in order:
        active=[j for j in active if hi[j,0]>lo[i,0]]
        pairs.extend((i,j) for j in active if hi[j,1]>lo[i,1] and hi[i,1]>lo[j,1])
        active.append(i)
    if not pairs:return [],zeros,area
    hits=[]
    for start in range(0,len(pairs),10000):
        subset=np.asarray(pairs[start:start+10000])
        i,j=subset.T
        axes=np.concatenate([n[i],n[j]],axis=1)
        p1=np.einsum('abc,adc->abd',axes,arr[i])
        p2=np.einsum('abc,adc->abd',axes,arr[j])
        dx=np.minimum(p1.max(2),p2.max(2))-np.maximum(p1.min(2),p2.min(2))
        hits+=subset[(dx>np.finfo('f8').eps).all(1)].tolist()
    return hits,zeros,area
def pack():
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(margin_method='ADD',margin=.0008,rotate=True,scale=True,shape_method='CONCAVE')
    bpy.ops.object.mode_set(mode='OBJECT')
def run(k):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    path=out/'low'/(k+'.glb')
    bpy.ops.import_scene.gltf(filepath=str(path))
    obj=next(o for o in bpy.context.scene.objects if o.type=='MESH')
    bpy.context.view_layer.objects.active=obj
    obj.select_set(True)
    mesh=obj.data
    bm=bmesh.new();bm.from_mesh(mesh);bm.normal_update()
    for e in bm.edges:
        e.seam=not e.is_manifold or e.link_faces[0].normal.dot(e.link_faces[1].normal)<.25
    bm.to_mesh(mesh);bm.free()
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.unwrap()
    bpy.ops.object.mode_set(mode='OBJECT')
    pack()
    pairs,zero,area=find(mesh)
    stats={'key':k,'faces':len(mesh.polygons),'initial_pairs':len(pairs),'initial_zero':zero,'initial_area':area}
    print(stats,flush=True)

    for step in range(6):
        if not pairs and not zero:break
        coords=uvstats(mesh)[0]
        u=coords[:,1]-coords[:,0];v=coords[:,2]-coords[:,0]
        bad=np.flatnonzero((u[:,0]*v[:,1]-u[:,1]*v[:,0])==0)
        isolate=np.unique(np.r_[np.asarray(pairs,dtype='i4').ravel(),bad])
        bm=bmesh.new();bm.from_mesh(mesh);bm.faces.ensure_lookup_table()
        for i in isolate:
            for e in bm.faces[int(i)].edges:e.seam=True
        bm.to_mesh(mesh);bm.free()
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.unwrap()
        bpy.ops.object.mode_set(mode='OBJECT')
        pack()
        nxt,znew,area=find(mesh)
        print(k,step,len(nxt),znew,area,flush=True)
        if (len(nxt)+znew)>=(len(pairs)+zero):
            pairs=nxt;zero=znew;break
        pairs=nxt;zero=znew
    for attempt in range(8):
        if not pairs:break
        print('ISOLATE',pairs[:3],flush=True)
        for n,i in enumerate(np.unique(np.asarray(pairs)[:,1])):
            for idx in mesh.polygons[int(i)].loop_indices:
                mesh.uv_layers.active.data[idx].uv.x+=1+n
        pack()
        pairs,zero,area=find(mesh)
    stats.update(overlaps=len(pairs),zero_area=zero,total_area=area)
    print(k,stats,flush=True)
    if not pairs and not zero and area>0 and area<=1:
        dst=out/'low'/(k+'_uv_refold.glb')
        assert not dst.exists()
        bpy.ops.export_scene.gltf(filepath=str(dst),export_format='GLB',export_normals=False,export_vertex_color='ACTIVE',export_active_vertex_color_when_no_material=True)
        stats['file']=str(dst)
    with (out/'qa'/(k+'_uv_refold.json')).open('x',encoding='utf8') as f:json.dump(stats,f,ensure_ascii=False,indent=2)
for k in sys.argv[sys.argv.index('--')+1:]:run(k)
