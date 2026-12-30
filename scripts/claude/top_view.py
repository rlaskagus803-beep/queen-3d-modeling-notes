"""정수리를 위, 뒤, 옆, 앞에서 찍는다. -- 파일 이름표"""
import bpy, sys, math; from mathutils import Euler, Vector
f, n = sys.argv[sys.argv.index('--') + 1:][:2]; R = 'D:/ai-tools/queen-local3d-1229/'
bpy.ops.wm.read_factory_settings(use_empty=True)
import shutil, os
if f.endswith('.vrm'): g = R + 'work/p/_v.glb'; shutil.copy(f, g); f = g
bpy.ops.import_scene.gltf(filepath=f); S = bpy.context.scene; S.render.engine = 'BLENDER_WORKBENCH'; h = S.display.shading; h.light = 'FLAT'; h.color_type = 'TEXTURE'; S.view_settings.view_transform = 'Standard'; S.display.render_aa = '8'
w = bpy.data.worlds.new('w'); S.world = w; w.color = (.35, .35, .38); h.background_type = 'WORLD'
z = max((o.matrix_world @ Vector(c)).z for o in bpy.data.objects if o.type == 'MESH' for c in o.bound_box); print('높이', z)
c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(c); S.camera = c; c.data.type = 'ORTHO'; c.data.ortho_scale = .42 * z / 1.7; S.render.resolution_x = S.render.resolution_y = 640
for i, (el, az) in enumerate(((5, 0), (45, 0), (89.9, 0), (45, 180), (10, 180), (20, 90), (30, 45))):
    e = Euler((math.radians(90 - el), 0, math.radians(az))); c.rotation_euler = e; c.location = Vector((0, 0, z * .925)) + e.to_matrix() @ Vector((0, 0, 5))
    for m, t in (('TEXTURE', 'c'), ('SINGLE', 'g')): h.color_type = m; h.light = 'FLAT' if t == 'c' else 'STUDIO'; S.render.filepath = R + f'work/p/top_{n}_{i}{t}.png'; bpy.ops.render.render(write_still=True)
