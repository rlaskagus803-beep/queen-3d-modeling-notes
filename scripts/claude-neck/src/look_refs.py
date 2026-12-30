"""blender -b -P look_refs.py -- <out dir> : read-only look at the necks of the three earlier queens."""
import sys, math
from pathlib import Path
import bpy
from mathutils import Vector
dst = Path(sys.argv[sys.argv.index('--') + 1])
dst.mkdir(parents=True)
src = Path('D:/ai-tools/queen-local3d-1229/out/세시안_GLB')
H = {'1': (1.40, -.22), '3': (1.372, 0)}
for key, name in [('1', '1_챠라쿠루_v5.glb'), ('3', '3_Pixal3D_파츠판_v4.glb')]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src / name))
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 24
    sc.cycles.use_denoising = True
    sc.render.resolution_x = sc.render.resolution_y = 700
    sc.render.film_transparent = True
    sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new('w'); w.use_nodes = True; sc.world = w
    next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND').inputs[1].default_value = .6
    s = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); s.data.energy = 2.2
    s.rotation_euler = (math.radians(50), 0, math.radians(-35)); sc.collection.objects.link(s)
    cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.type = 'ORTHO'; cam.data.ortho_scale = .22
    hide = ('Rose', 'Curls', 'HairBack', 'Pearls', 'Earrings', 'Hair', 'Spring_01', 'Spring_02', 'Spring_03', 'Spring_04', 'Spring_08')
    def shoot(tag):
        for a in (0, 35, 90):
            r = math.radians(a); z, y = H[key]; t = Vector((0, y, z))
            cam.location = t + Vector((4 * math.sin(r), -4 * math.cos(r), 0))
            cam.rotation_euler = (t - cam.location).to_track_quat('-Z', 'Y').to_euler()
            sc.render.filepath = str(dst / f'{key}_{tag}_{a}.png'); bpy.ops.render.render(write_still=True)
    shoot('full_tex')
    for o in sc.objects:
        if o.type == 'MESH' and o.name.startswith(hide): o.hide_render = True
    shoot('bare_tex')
    m = bpy.data.materials.new('clay'); m.use_nodes = True
    next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs['Base Color'].default_value = (.5, .5, .5, 1)
    for o in sc.objects:
        if o.type == 'MESH':
            for sl in o.material_slots: sl.material = m
    shoot('bare_clay')
print('DONE')
