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
studio=setting/sys.argv[-2]/'Queen_NoRose_150k.blend'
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
'bottom':(0,-88,[415,-44,-1110],.493),
}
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
