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

import bpy,hashlib
pub=setting/sys.argv[-1]
bl=pub/'Queen_NoRose_150k.blend'
gm=pub/'Queen_NoRose_150k.glb'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
bpy.ops.wm.open_mainfile(filepath=str(bl),load_ui=False)
scene=bpy.context.scene
def stats():
    m=[o for o in bpy.context.scene.objects if o.type=='MESH']
    return dict(meshes=len(m),triangles=sum(len(ob.data.loop_triangles) for ob in m),materials=len(bpy.data.materials),uv_meshes=sum(int(bool(ob.data.uv_layers)) for ob in m),color_meshes=sum(int(bool(ob.data.color_attributes)) for ob in m),lights=sum(int(ob.type=='LIGHT') for ob in bpy.context.scene.objects),cameras=sum(int(ob.type=='CAMERA') for ob in bpy.context.scene.objects),images=[[im.name,im.size[:],bool(im.packed_file)] for im in bpy.data.images if im.source=='FILE'])
info={'blend':stats()}
assert info['blend']['lights']==4 and info['blend']['cameras']==1
assert len(info['blend']['images'])==13 and all(q[2] for q in info['blend']['images'])
print('blend re-opened',info['blend'],flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(gm))
info['glb']=stats()
print('glb re-opened',info['glb'],flush=True)
assert info['glb']['meshes']==info['blend']['meshes']
assert len(info['glb']['images'])==13
assert info['glb']['uv_meshes']==info['blend']['uv_meshes']
assert info['glb']['color_meshes']==info['blend']['color_meshes']
info['sha256']={f.name:digest(f) for f in [bl,gm]}
print('baseline',info['sha256'])

assert 145000<=info['glb']['triangles']<=155000
import math
from mathutils import Vector
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.samples=6
scene.cycles.max_bounces=4
scene.cycles.use_denoising=True
scene.render.resolution_x=960;scene.render.resolution_y=820;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA';scene.render.film_transparent=True
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
scene.view_settings.exposure=-.24
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='OPTIX';prefs.refresh_devices()
for dev in prefs.devices:dev.use=dev.type=='OPTIX'
scene.cycles.device='GPU'
world=bpy.data.worlds.new('Slate studio');world.use_nodes=True
world.node_tree.nodes.get('Background').inputs[0].default_value=(.43,.48,.65,1)
world.node_tree.nodes.get('Background').inputs[1].default_value=.50
scene.world=world
roll=scene.collection
def area(name,xyz,power,width,tone,target=(0,0,1.12)):
    bulb=bpy.data.lights.new(name,'AREA')
    bulb.shape='DISK';bulb.energy=power;bulb.size=width;bulb.color=tone
    ob=bpy.data.objects.new(name,bulb);roll.objects.link(ob)
    ob.location=xyz;ob.rotation_euler=(Vector(target)-ob.location).to_track_quat('-Z','Y').to_euler()
area('Key',(-1.7,-2.4,3.0),105,2.1,(1,.82,.69))
area('Fill',(1.8,-1.8,1.9),64,2.4,(.77,.85,1))
area('Rim',(1.1,1.4,2.25),135,1.5,(1,.67,.55))
area('Hair light',(-.8,.7,2.6),48,1.25,(1,.92,.89),(0,0,1.45))
cam=bpy.data.objects.new('Lookdev camera',bpy.data.cameras.new('Lookdev camera'));roll.objects.link(cam)
scene.camera=cam;cam.data.type='ORTHO';cam.data.ortho_scale=1.835;cam.data.clip_end=1000


from math import sin,cos,radians
unit=1.7/1216;origin=np.array([414.6,0,-1215])
def locate(x):return (np.asarray(x)-origin)*unit
scene_dir=setting/'Before_I'
scene_dir.mkdir()

cam=scene.camera
scene.render.resolution_x=758;scene.render.resolution_y=758
scene.cycles.samples=7
views={
'neck_0':(0,0,[422,-13,-227],.179),
'neck_35':(35,0,[422,-13,-227],.179),
'neck_90':(90,0,[422,-13,-226],.179),
'waist_0':(0,0,[414,-99,-496],.235),
'waist_25':(25,0,[414,-99,-496],.235),
'under':(0,-73,[415,-61,-890],.478),
'below':(180,-75,[415,-59,-901],.409),
'back_below':(180,-78,[415,-59,-894],.37),
'bottom':(0,-88,[415,-44,-1110],.493),
}
def run(mode):
    for k,(deg,pitch,loc,zoom) in views.items():
        if mode!='flat' and k not in ('below','back_below'):continue
        a=radians(deg);el=radians(pitch)
        target=Vector(locate(loc))
        cam.location=target+Vector((4*sin(a)*cos(el),-4*cos(a)*cos(el),4*sin(el)))
        cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
        cam.data.ortho_scale=zoom
        dst=scene_dir/(k+'_'+mode+'.png');assert not dst.exists()
        scene.render.filepath=str(dst)
        bpy.ops.render.render(write_still=True)
run('lit')
# Check source base color on the exported mesh, then a matte clay pass.
scene.view_settings.view_transform='Standard';scene.view_settings.look='None';scene.view_settings.exposure=0
for material in bpy.data.materials:
    nt=material.node_tree
    if nt is None:continue
    bs=next((v for v in nt.nodes if v.type=='BSDF_PRINCIPLED'),None)
    if bs is None:continue
    source=bs.inputs['Base Color']
    out_node=next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL')
    emit=nt.nodes.new('ShaderNodeEmission')
    if source.is_linked:nt.links.new(source.links[0].from_socket,emit.inputs['Color'])
    else:emit.inputs['Color'].default_value=source.default_value
    nt.links.new(emit.outputs[0],out_node.inputs['Surface'])
run('flat')
scene.view_settings.view_transform='AgX';scene.view_settings.look='AgX - Medium High Contrast';scene.view_settings.exposure=-.24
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
