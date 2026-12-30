import bpy,bmesh,sys,math,json,hashlib,time
from pathlib import Path
from mathutils import Vector
import numpy as np
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/glove_preparation_04')
cfg=json.loads((root/'recipe.json').read_text(encoding='utf8'))
src=Path(cfg['source'])
digest=hashlib.sha256(src.read_bytes()).hexdigest()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(src))
obj=next(o for o in bpy.context.scene.objects if o.type=='MESH')
mesh=obj.data
bpy.context.view_layer.objects.active=obj
obj.select_set(True)
lo=Vector([min(v[i] for v in obj.bound_box) for i in range(3)])
hi=Vector([max(v[i] for v in obj.bound_box) for i in range(3)])
center=(lo+hi)/2
span=max(hi-lo)
unit=span*cfg['ortho_span']/cfg['frame_px']
cx=cfg['frame_px']/2
p0,p1=cfg['wrist_line']
origin=Vector((center.x+(p0[0]-cx)*unit,center.y,center.z+(cx-p0[1])*unit))
normal=Vector((p1[1]-p0[1],0,p1[0]-p0[0])).normalized()
stats={'source':str(src),'sha256':digest,'input':[len(mesh.vertices),len(mesh.polygons)],'camera_original_center':list(center),'camera_original_span':span}
bm=bmesh.new()
bm.from_mesh(mesh)
bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),plane_co=origin,plane_no=normal,clear_outer=True)
bmesh.ops.triangulate(bm,faces=[f for f in bm.faces if len(f.verts)>3])
bm.to_mesh(mesh)
bm.free()
mesh.update()
def vertices():
    p=np.empty(len(mesh.vertices)*3,dtype='f4')
    mesh.vertices.foreach_get('co',p)
    return p.reshape(-1,3)
def edges():
    e=np.empty(len(mesh.edges)*2,dtype='i4')
    mesh.edges.foreach_get('vertices',e)
    return e.reshape(-1,2)
def labels():
    e=edges()
    a=np.arange(len(mesh.vertices),dtype='i4')
    while True:
        minimum=a[e].min(1)
        nxt=a.copy()
        for i in range(2):np.minimum.at(nxt,a[e[:,i]],minimum)
        nxt=nxt[nxt]
        if (a==nxt).all():break
        a=nxt
    return a
p=vertices();x=cx+(p[:,0]-center.x)/unit;y=cx-(p[:,2]-center.z)/unit
lab=labels()
keys,count=np.unique(lab,return_counts=True)
drop=[]
info=[]
for key,nt in zip(keys,count):
    idx=lab==key
    x0,x1,y0,y1=x[idx].min(),x[idx].max(),y[idx].min(),y[idx].max()
    for reg in cfg['cuff_regions']:
        if reg[0]<=(x0+x1)/2<=reg[2] and reg[1]<=(y0+y1)/2<=reg[3]:
            drop.append(key)
            info.append({'vertices':int(nt),'extents':list(map(float,[x0,y0,x1,y1]))})
            break
print('Cuff only',info,flush=True)
assert len(info)==3 and np.max(count)>sum(d['vertices'] for d in info)
bm=bmesh.new();bm.from_mesh(mesh)
bm.verts.ensure_lookup_table()
bmesh.ops.delete(bm,geom=[bm.verts[int(i)] for i in np.where(np.isin(lab,drop))[0]],context='VERTS')
bm.to_mesh(mesh);bm.free();mesh.update()
stats['removed_cuff_only']=info
stats['cropped']=[len(mesh.vertices),len(mesh.polygons)]
print('cropped',stats['cropped'],flush=True)
p=vertices().astype('f8');edge=edges()
v0,v1=edge.T
row=np.r_[v0,v1];col=np.r_[v1,v0]
degree=np.bincount(row,minlength=len(p))
assert degree.min()>0
for _ in range(cfg['passes']):
    for k in cfg['strength']:
        mean=np.column_stack([np.bincount(row,weights=x[col],minlength=len(p)) for x in p.T])/degree[:,None]
        p+=k*(mean-p)
assert np.isfinite(p).all()
mesh.vertices.foreach_set('co',p.astype('f4').ravel())
mesh.update()
print('smoothed',flush=True)
def export(name):
    target=root/'output'/f'{name}.glb'
    assert not target.exists()
    assert len(mesh.color_attributes)>0
    result=bpy.ops.export_scene.gltf(filepath=str(target),export_format='GLB',export_normals=False,export_vertex_color='ACTIVE',export_active_vertex_color_when_no_material=True)
    assert 'FINISHED' in result and target.is_file()
    stats[name]={'vertices':len(mesh.vertices),'triangles':sum(len(f.vertices)-2 for f in mesh.polygons),'colors':list(mesh.color_attributes.keys()),'uv':list(mesh.uv_layers.keys()),'path':str(target),'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    print(name,stats[name],flush=True)
export('glove_42_preserved')
target=cfg['pair_triangles']//2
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
export('glove_42_uv')
assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
with (root/'check'/'geometry_verified.json').open('x',encoding='utf8') as f:json.dump(stats,f,indent=2)
