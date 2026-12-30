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
    obj=make_mesh(k,d['v'],d['f'],mat,d['uv'],d['normal'])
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

replace('legs',new_texture=stage/'legs.png')
replace('boot',pub/'models',new_texture=stage/'boot.png')
replace('skirt',pub/'models',new_texture=stage/'skirt.png')
accessory('waist','Waist overlap',.49,.01,.19)
sock=accessory('boot_patch','Boot shaft and tread',.68,.01,.18)
twin=sock.copy();model.objects.link(twin);twin.name=sock.name+' | reflected'
twin.scale.x=-1;twin.location.x=(415.-origin[0])*2*unit
accessory('skirt_patch','Skirt edge patches',.60,.01,.18)

for obj in model.objects:
    if obj.type=='MESH' and obj.name not in ['legs','boot','boot | reflected','Boot shaft and tread','Boot shaft and tread | reflected']:obj.hide_render=True

cam=scene.camera
scene.render.resolution_x=758;scene.render.resolution_y=758
scene.cycles.samples=7

views={'legs_back':(180,-31,[415,-46,-742],.637),'legs_front':(0,0,[415,-46,-742],.754),'boots':(27,19,[416,-41,-960],.352)}
def run(mode):
    for k,(deg,pitch,loc,zoom) in views.items():
        a=radians(deg);el=radians(pitch)
        target=Vector(locate(loc))
        cam.location=target+Vector((4*sin(a)*cos(el),-4*cos(a)*cos(el),4*sin(el)))
        cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
        cam.data.ortho_scale=zoom
        dst=scene_dir/(k+'_'+mode+'.png');assert not dst.exists()
        scene.render.filepath=str(dst)
        bpy.ops.render.render(write_still=True)
run('lit')
m=bpy.data.materials.new("Surface inspection")
bs=m.node_tree.nodes.get('Principled BSDF')
bs.inputs['Base Color'].default_value=(.56,.52,.5,1)
bs.inputs['Roughness'].default_value=.80
for ob in scene.objects:
    if ob.type!='MESH':continue
    if not ob.data.materials:ob.data.materials.append(m)
    for slot in ob.material_slots:slot.material=m
area=bpy.data.lights.new('Inspection bounce','AREA')
area.energy=60;area.size=1.5
obj=bpy.data.objects.new('Inspection bounce',area);scene.collection.objects.link(obj)
obj.location=(.34,-1.15,-1.1)
obj.rotation_euler=(Vector((0.,0.,.48))-obj.location).to_track_quat('-Z','Y').to_euler()
run('clay')
scene.view_settings.view_transform='Standard';scene.view_settings.look='None';scene.view_settings.exposure=0
