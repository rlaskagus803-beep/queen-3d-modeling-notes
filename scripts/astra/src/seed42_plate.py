import bpy, sys, math, json
from pathlib import Path
from mathutils import Vector
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/head_preparation_03')
files=[Path(x) for x in sys.argv[sys.argv.index('--')+1:]]
for source in files:
    assert source.parent==root/'output' and source.suffix=='.glb' and source.stem.startswith(('head_42_', 'head_7_'))
    prefix=source.stem
    rendered=root/'ref'
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=str(source))
    objs=[o for o in sc.objects if o.type=='MESH']
    assert objs
    bounds=[ob.matrix_world@Vector(v) for ob in objs for v in ob.bound_box]
    lo=Vector([min(v[i] for v in bounds) for i in range(3)])
    hi=Vector([max(v[i] for v in bounds) for i in range(3)])
    center=(lo+hi)/2
    span=max(hi-lo)
    info={'source':source.name, 'blender':bpy.app.version_string,'bounds':[list(lo),list(hi)],'objects':[{'name':ob.name, 'vertices':len(ob.data.vertices),'faces':len(ob.data.polygons),'color':list(ob.data.color_attributes.keys())} for ob in objs]}
    print('GLB inspection',info,flush=True)
    with (rendered/'import.json').open('x') as f:json.dump(info,f,indent=2)
    ref=json.loads((Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')/'ref/import.json').read_text())
    low,high=[Vector(v) for v in ref['bounds']]
    center=(low+high)/2
    span=max(high-low)
    cd=bpy.data.cameras.new('Inspection')
    c=bpy.data.objects.new('Inspection',cd)
    sc.collection.objects.link(c)
    sc.camera=c
    cd.type='ORTHO'
    cd.ortho_scale=span*1.15
    cd.clip_start=span*0.02
    cd.clip_end=span*30
    sc.render.engine='BLENDER_WORKBENCH'
    sc.render.resolution_percentage=100
    sc.render.resolution_x=sc.render.resolution_y=640
    sc.render.image_settings.file_format='PNG'
    sc.render.image_settings.color_mode='RGBA'
    sc.render.film_transparent=True
    sc.view_settings.view_transform='Standard'
    sc.display.shading.light='STUDIO'
    sc.display.shading.color_type='SINGLE'
    sc.display.shading.single_color=(0.72,0.70,0.70)
    sc.display.shading.show_cavity=True
    sc.display.shading.show_object_outline=False
    sc.display.render_aa='8'
    views=[(str(deg).zfill(3),Vector((math.sin(math.radians(deg)),-math.cos(math.radians(deg)),0))) for deg in range(0,360,45)]
    views.extend([('top',Vector((0,0,1))),('below',Vector((0,0,-1)))])
    cfg=json.loads((root/'recipe.json').read_text(encoding='utf8'))
    plate=cfg['plate']
    width=plate['frame'][2]-plate['frame'][0]
    eye=plate['raw_eyes']
    chin=json.loads((root/'check'/'measurements.json').read_text())['smoothed_chin']
    delta=span*cfg['scale']/cfg['image']
    dist=(chin-eye)*delta/plate['eyes_chin']
    eyeZ=center.z+(cfg['image']/2-eye)*delta
    center.z=eyeZ-((plate['frame'][1]+plate['frame'][3])/2-plate['eyes'][1])*dist
    center.y=(lo.y+hi.y)/2
    cd.ortho_scale=width*dist
    sc.render.resolution_x=sc.render.resolution_y=plate['resolution']
    sc.display.shading.single_color=plate['gray']
    for key,(tag,axis) in zip(('front','left','back'),views[:6:2]):
        c.location=center+axis*span*4
        c.rotation_euler=(-axis).to_track_quat('-Z','Y').to_euler()
        sc.render.filepath=str(rendered/f'plate-{key}.png')
        bpy.ops.render.render(write_still=True)
