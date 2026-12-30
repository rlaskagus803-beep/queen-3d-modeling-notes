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

import bpy,math,mathutils,hashlib
from mathutils import Vector
from math import pi,cos,sin,radians
stage=setting/'surface_H'
studio=setting/'Queen_150k_G'/'Queen_NoRose_150k.blend'
bpy.ops.wm.open_mainfile(filepath=str(studio),load_ui=False)
scene=bpy.context.scene
model=bpy.data.collections.get('Rose omitted | Fitting and look development')
scene_dir=setting/sys.argv[-1]
scene_dir.mkdir()
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='OPTIX';prefs.refresh_devices()
for dev in prefs.devices:dev.use=dev.type=='OPTIX'
scene.cycles.device='GPU'
unit=1.7/1216
origin=np.array([414.6,0,-1215])
def locate(x):return (np.asarray(x)-origin)*unit
def make_mesh(key,v,f,mat=None,uv=None,norm=None,col=None):
    mesh=bpy.data.meshes.new(key)
    v=np.asarray(v);f=np.array(f,'i4')
    mesh.vertices.add(len(v));mesh.vertices.foreach_set('co',np.asarray(locate(v),'f4').ravel())
    mesh.loops.add(f.size);mesh.loops.foreach_set('vertex_index',f.ravel())
    mesh.polygons.add(len(f));mesh.polygons.foreach_set('loop_start',np.arange(len(f),dtype='i4')*3)
    mesh.update(calc_edges=True)
    mesh.polygons.foreach_set('use_smooth',np.ones(len(f),dtype=bool))
    if uv is not None:
        uv=uv.copy();uv[:,1]=1-uv[:,1]
        lyr=mesh.uv_layers.new(name='Atlas')
        lyr.data.foreach_set('uv',np.asarray(uv[f],'f4').ravel())
    if norm is not None:
        mesh.normals_split_custom_set_from_vertices(norm.tolist())
    if col is not None:
        attr=mesh.color_attributes.new('Color','FLOAT_COLOR','POINT')
        attr.data.foreach_set('color',np.c_[col,np.ones(len(col))].astype('f4').ravel())
    if mat:mesh.materials.append(mat)
    ob=bpy.data.objects.new(key,mesh);model.objects.link(ob)
    return ob

def mksurf(key,base=None,tex=None,attr=None,metal=0,rough=.5,glow=.16):
    m=bpy.data.materials.new('Trial '+key);m.use_nodes=True
    tree=m.node_tree
    bs=tree.nodes.get('Principled BSDF')
    bs.inputs['Roughness'].default_value=rough
    bs.inputs['Metallic'].default_value=metal
    if base is not None:
        bs.inputs['Base Color'].default_value=(*base,1)
        bs.inputs['Emission Color'].default_value=(*base,1)
    else:
        if tex:
            node=tree.nodes.new('ShaderNodeTexImage')
            node.image=bpy.data.images.load(str(tex))
            node.image.pack()
            node.interpolation='Linear'
        else:
            node=tree.nodes.new('ShaderNodeVertexColor');node.layer_name=attr
        node.location=(-540,260)
        tree.links.new(node.outputs['Color'],bs.inputs['Base Color'])
        tree.links.new(node.outputs['Color'],bs.inputs['Emission Color'])
    bs.inputs['Emission Strength'].default_value=glow
    return m


def replace(k,geom=stage,new_texture=None):
    ob=bpy.data.objects[k];mat=ob.data.materials[0]
    twins=[o for o in model.objects if o.data==ob.data and o!=ob]
    if new_texture is not None:
        tex=next(n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE')
        old=tex.image
        tex.image=bpy.data.images.load(str(new_texture));tex.image.pack()
        if old.users==0:bpy.data.images.remove(old)
    ob.name='Superseded '+k;ob.data.name=ob.name
    d=np.load(geom/(k+'.npz'))
    faces=d['f']
    if k=='skirt':
        # Three isolated sliver flaps, each with two free edges and one shared by three faces.
        _,ii=np.unique(d['v'],axis=0,return_inverse=True)
        edges=ii.reshape(-1)[faces][:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        _,inv,ct=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True,return_inverse=True)
        flag=np.all(np.sort(ct[inv.reshape(-1,3)],axis=1)==[1,1,3],axis=1)
        assert np.nonzero(flag)[0].tolist()==[2949,3538,10360]
        faces=faces[~flag]
    obj=make_mesh(k,d['v'],faces,mat,d['uv'],d['normal'])
    for t in twins:t.data=obj.data
    bpy.data.objects.remove(ob,do_unlink=True)
    return obj
def accessory(k,display,rough=.56,metal=0.,glow=.20,geom=stage):
    d=np.load(geom/(k+'.npz'))
    mat=mksurf(display,attr='Color',rough=rough,metal=metal,glow=glow)
    return make_mesh(display,d['v'],d['f'],mat,norm=d['normal'],col=d['c'])
replace('head')
replace('upper',new_texture=stage/'upper.png')
accessory('neck','Continuous throat',.64,0,.28)
accessory('trim','Collar braid',.31,.55,.16)

replace('legs',new_texture=stage/'leg_refined.png')
replace('boot',pub/'models',new_texture=stage/'boot.png')
replace('skirt',pub/'models',new_texture=stage/'skirt.png')
accessory('waist','Waist overlap',.49,.01,.19)
sock=accessory('boot_patch','Boot shaft and tread',.68,.01,.18)
twin=sock.copy();model.objects.link(twin);twin.name=sock.name+' | reflected'
twin.scale.x=-1;twin.location.x=(415.-origin[0])*2*unit
accessory('skirt_patch','Skirt edge patches',.60,.01,.18)

meshes={'upper':bpy.data.objects['upper']}
cam=scene.camera
def aim(deg):
    ang=radians(deg)
    cam.location=(4*sin(ang),-4*cos(ang),.85)
    cam.rotation_euler=(Vector((0,0,.85))-cam.location).to_track_quat('-Z','Y').to_euler()
aim(0)
scene.render.filepath='//queen_studio.png'
scene['description']='Queen | Seed 42 | Static, lightweight, rose omitted | Connected neckline, collar, fitted waist, boot and skirt interior inspection'
scene['source']='Generated parts from this trial only. See technical notes alongside the scene.'
for screen in bpy.data.screens:
    for a in screen.areas:
        if a.type=='VIEW_3D':
            space=a.spaces.active
            space.region_3d.view_perspective='CAMERA'
            space.overlay.show_overlays=False
            space.shading.color_type='TEXTURE'
bpy.ops.object.select_all(action='DESELECT')
for ob in model.objects:ob.select_set(True)
bpy.context.view_layer.objects.active=meshes['upper']
blendpath=scene_dir/'Queen_NoRose_150k.blend'
assert not blendpath.exists()
bpy.ops.wm.save_as_mainfile(filepath=str(blendpath),compress=True)
glb=scene_dir/'Queen_NoRose_150k.glb'
assert not glb.exists()
op=bpy.ops.export_scene.gltf(filepath=str(glb),export_format='GLB',use_selection=True,export_texcoords=True,export_normals=True,export_materials='EXPORT',export_vertex_color='MATERIAL',export_cameras=False,export_lights=False,export_animations=False)
assert 'FINISHED' in op
print('packaged',blendpath.stat().st_size,glb.stat().st_size,flush=True)
for v in [0,180,35,90]:
    aim(v)
    scene.render.filepath=str(scene_dir/('lit_%03d.png'%v))
    bpy.ops.render.render(write_still=True)
    print('lit',v,flush=True)
aim(0)
