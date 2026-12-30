"""머리만 뽑은 3D를 얼굴이 크게 보이게 다시 찍는다. blender -b --factory-startup -P headshot.py -- 출력폴더 파일..."""
import bpy, sys, math, os, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]
for src in a[1:]:
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
    S = bpy.context.scene; o = next(x for x in S.objects if x.type == 'MESH'); v = np.empty(len(o.data.vertices) * 3, 'f'); o.data.vertices.foreach_get('co', v); v = v.reshape(-1, 3); M = np.array(o.matrix_world); P = v @ M[:3, :3].T + M[:3, 3]
    lo, hi = Vector(P.min(0)), Vector(P.max(0)); d = hi - lo; m = (lo + hi) / 2; o.data.color_attributes.active_color = o.data.color_attributes[0]; o.data.shade_smooth()
    S.render.engine = 'BLENDER_WORKBENCH'; h = S.display.shading; S.render.film_transparent = True; S.display.render_aa = '8'; S.view_settings.view_transform = 'Standard'
    c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(c); S.camera = c; c.data.type = 'ORTHO'; c.data.clip_end = 100
    H = d.z * 1.04; S.render.resolution_y = 1000; S.render.resolution_x = 1150; c.data.ortho_scale = H * 1.15; n = os.path.basename(src)[:-4]
    for k in 'cg':
        if k == 'c': h.light = 'FLAT'; h.color_type = 'VERTEX'; h.show_cavity = False
        else: h.light = 'STUDIO'; h.color_type = 'SINGLE'; h.single_color = (.72, .70, .70); h.show_cavity = True; h.cavity_type = 'BOTH'
        for w, t in (('front', 0), ('quarter', 35), ('side', 90), ('back', 180)):
            t = math.radians(t); c.location = m + Vector((math.sin(t), -math.cos(t), 0)) * 20; c.rotation_euler = (math.pi / 2, 0, t); S.render.filepath = f'{a[0]}/{n}_z{k}_{w}.png'; bpy.ops.render.render(write_still=True)
