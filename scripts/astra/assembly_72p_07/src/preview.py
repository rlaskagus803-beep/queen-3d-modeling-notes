from pathlib import Path
import sys,json,struct
import numpy as np
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/trial_64p_05')
cfg=json.loads((root/'settings.json').read_text())
import bpy,math,hashlib
from mathutils import Matrix,Vector
work=root/'rose_free_fit_06'
def read(path):return json.loads(path.read_text(encoding='utf8'))
d=read(work/'reference.json')
extra=read(work/'measurements.json')
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
resolution=(832,1216)
units=cfg['unit']
output=work/'qa'
rawBounds=np.array(read(root.parent/'ref'/'import.json')['bounds'])*units
headRecipe=read(root.parent/'head_preparation_03'/'recipe.json')
icp=read(root/'qa'/'fringe_42_icp.json')['icp'][-1]

output=Path(sys.argv[-1])
stats={}
objects=[]
for key in [*d['pieces'],'neck']:
    p=output/(key+'.glb')
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.import_scene.gltf(filepath=str(p))
    ob=next(o for o in bpy.context.selected_objects if o.type=='MESH')
    ob.name=key
    ob.scale=(units,units,units)
    objects.append(ob)
    if key in ['glove','sleeve','boot']:
        partner=ob.copy();scene.collection.objects.link(partner)
        partner.name=key+'_mirror'
        partner.scale[0]*=-1
        partner.location.x=2*d['mirrorX']
        objects.append(partner)
for o in objects:stats[o.name]=len(o.data.polygons)
scene.camera=bpy.data.objects.new('Orthographic fit test',bpy.data.cameras.new('Orthographic fit test'))
scene.collection.objects.link(scene.camera)
cam=scene.camera
cam.data.type='ORTHO'
cam.data.ortho_scale=resolution[1]
cam.data.clip_start=1
cam.data.clip_end=10000
scene.render.engine='BLENDER_WORKBENCH'
scene.render.resolution_x,scene.render.resolution_y=resolution
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGBA'
scene.render.film_transparent=True
scene.view_settings.view_transform='Standard'
style=scene.display.shading
style.light='FLAT';style.color_type='VERTEX'
style.show_object_outline=False
scene.display.render_aa='8'
scene.render.use_file_extension=True
with (output/'measured_positions.json').open('x',encoding='utf8') as f:json.dump(stats,f,ensure_ascii=False,indent=2)
for view in [0,45,90,180]:
    a=math.radians(view)
    axis=Vector((math.sin(a),-math.cos(a),0.))
    cam.location=Vector((resolution[0]/2,0.,-resolution[1]/2))+axis*3000
    cam.rotation_euler=(-axis).to_track_quat('-Z','Y').to_euler()
    for mode in ('rgb','grey') if view in [0,45] else ('rgb',):
        if mode=='grey':
            style.color_type='SINGLE';style.single_color=(.72,.7,.7);style.light='STUDIO';style.show_cavity=True
        else:
            style.color_type='VERTEX';style.light='FLAT';style.show_cavity=False
        dst=output/f'projection_{mode}_{view:03}.png'
        assert not dst.exists()
        scene.render.filepath=str(dst)
        bpy.ops.render.render(write_still=True)
        print('projected',view,mode,flush=True)
