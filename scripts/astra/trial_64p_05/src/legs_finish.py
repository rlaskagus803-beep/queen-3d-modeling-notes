import bpy,bmesh,sys,math,json,hashlib,time
from pathlib import Path
from mathutils import Vector
import numpy as np
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/trial_64p_05')
cfg=json.loads((root/'legs_finish.json').read_text(encoding='utf8'))
src=root/'output'/cfg['source']
digest=hashlib.sha256(src.read_bytes()).hexdigest()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(src))
obj=next(o for o in bpy.context.scene.objects if o.type=='MESH')
mesh=obj.data
bpy.context.view_layer.objects.active=obj
obj.select_set(True)
stats={'original':str(src),'sha256':digest,'original_count':len(mesh.polygons)}
def export(name):
    target=root/'output'/f'{name}.glb'
    assert not target.exists()
    assert len(mesh.color_attributes)>0
    result=bpy.ops.export_scene.gltf(filepath=str(target),export_format='GLB',export_normals=False,export_vertex_color='ACTIVE',export_active_vertex_color_when_no_material=True)
    assert 'FINISHED' in result and target.is_file()
    stats[name]={'vertices':len(mesh.vertices),'triangles':sum(len(f.vertices)-2 for f in mesh.polygons),'colors':list(mesh.color_attributes.keys()),'uv':list(mesh.uv_layers.keys()),'path':str(target),'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    print(name,stats[name],flush=True)
target=cfg['target']
mod=obj.modifiers.new('Collapse','DECIMATE')
mod.decimate_type='COLLAPSE'
mod.ratio=target/len(mesh.polygons)
mod.use_collapse_triangulate=True
bpy.ops.object.modifier_apply(modifier=mod.name)
mesh=obj.data
print('collapsed',len(mesh.vertices),len(mesh.polygons),flush=True)
stats['collapse_triangles_before_validation']=len(mesh.polygons)
def inspect_duplicates(mesh):
    ids=np.array([tuple(sorted(f.vertices)) for f in mesh.polygons],dtype=np.int32)
    return len(ids)-len(np.unique(ids,axis=0))
stats['duplicates_before_validation']=inspect_duplicates(mesh)
stats['validation_changed']=mesh.validate(verbose=True)
stats['validated_triangles']=len(mesh.polygons)
stats['duplicates_after_validation']=inspect_duplicates(mesh)
print('VALIDATED',stats,flush=True)
assert stats['duplicates_after_validation']==0
assert not mesh.validate(verbose=True)
assert stats['collapse_triangles_before_validation']-len(mesh.polygons)==stats['duplicates_before_validation']
mesh.update()
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project()
bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.pack_islands(margin_method='FRACTION',margin=cfg['uv_margin'])
bpy.ops.object.mode_set(mode='OBJECT')
def overlaps(tris):
    lo,hi=tris.min(1),tris.max(1)

    va=tris[:,1]-tris[:,0];vb=tris[:,2]-tris[:,0]
    areas=np.abs(va[:,0]*vb[:,1]-va[:,1]*vb[:,0])/2
    edges=tris-np.roll(tris,1,axis=1)
    normals=np.stack([edges[:,:,1],-edges[:,:,0]],axis=2)
    pairs=[]
    eps=np.finfo('f8').eps
    for i in range(len(tris)):
        ids=np.flatnonzero(np.all((lo[i]<hi[i+1:])&(hi[i]>lo[i+1:]),axis=1))+i+1
        if not len(ids):continue
        axes=np.concatenate([np.broadcast_to(normals[i],normals[ids].shape),normals[ids]],axis=1)
        p1=np.einsum('abc,dc->abd',axes,tris[i])
        p2=np.einsum('abc,adc->abd',axes,tris[ids])
        overlap=np.minimum(p1.max(2),p2.max(2))-np.maximum(p1.min(2),p2.min(2))
        pairs.extend([[int(i),int(j)] for j in ids[np.all(overlap>eps,axis=1)]])

    return pairs
def uvdata():
    ar=np.empty(2*len(mesh.loops),dtype='f4')
    mesh.uv_layers.active.data.foreach_get('uv',ar)
    return ar.reshape(-1,3,2).astype('f8')
p=uvdata()
pairs=overlaps(p)
print('overlap count',len(pairs),flush=True)
stats['overlap_before']=len(pairs)
for attempt in range(2):
    if not pairs:break
    isolate=np.unique(np.asarray(pairs).ravel())
    n=0
    for i in isolate:
        n+=1
        loops=mesh.polygons[int(i)].loop_indices
        for idx in loops:
            uv=mesh.uv_layers.active.data[idx].uv
            uv.x+=1+(n%16)
            uv.y+=1+(n//16)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(margin_method='FRACTION',margin=cfg['uv_margin'])
    bpy.ops.object.mode_set(mode='OBJECT')
    pairs=overlaps(uvdata())
    print('isolated',len(isolate),'remaining',len(pairs),flush=True)
stats['overlap_after']=len(pairs)
assert not pairs
uv=uvdata()
a=uv[:,1]-uv[:,0];b=uv[:,2]-uv[:,0]
areas=np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])/2
stats['zero_area']=int((areas==0).sum())
stats['coverage']=float(areas.sum())
assert stats['zero_area']==0
assert not mesh.validate(verbose=True)
export('legs_11_uv')
with (root/'qa'/'legs_uv.json').open('x',encoding='utf8') as out:json.dump(stats,out,indent=2)
