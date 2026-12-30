"""npz의 메쉬(Vz, F, C)를 빠르게 찍어 본다. blender -b --factory-startup -P quick.py -- 출력.png npz..."""
import bpy, sys, math, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene
for p in a[1:]:
    q = np.load(p); m = bpy.data.meshes.new('m'); m.from_pydata(q['Vz'].tolist(), [], q['F'].tolist()); o = bpy.data.objects.new('m', m); S.collection.objects.link(o); c = m.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); c.data.foreach_set('color', np.c_[q['C'], np.ones(len(q['C']))].astype('f').ravel()); m.color_attributes.active_color = c; m.shade_smooth()
S.render.engine = 'BLENDER_WORKBENCH'; h = S.display.shading; S.render.film_transparent = False; S.display.render_aa = '8'; S.view_settings.view_transform = 'Standard'; S.world = bpy.data.worlds.new('w'); S.world.color = (.75, .75, .77)
c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(c); S.camera = c; c.data.type = 'ORTHO'; c.data.clip_end = 100; S.render.resolution_x = S.render.resolution_y = 700; c.data.ortho_scale = .74; from pathlib import Path; L = []
for k in 'cg':
    if k == 'c': h.light = 'FLAT'; h.color_type = 'VERTEX'; h.show_cavity = False
    else: h.light = 'STUDIO'; h.color_type = 'SINGLE'; h.single_color = (.72, .70, .70); h.show_cavity = False
    for t in (0, 35, 90): t = math.radians(t); c.location = Vector((0, 0, .02)) + Vector((math.sin(t), -math.cos(t), 0)) * 10; c.rotation_euler = (math.pi / 2, 0, t); S.render.filepath = f'{a[0][:-4]}_{k}{len(L)}.png'; L.append(S.render.filepath); bpy.ops.render.render(write_still=True)
I = [bpy.data.images.load(p) for p in L]; A = [np.array(i.pixels[:]).reshape(700, 700, 4) for i in I]; O = np.vstack([np.hstack(A[3:]), np.hstack(A[:3])]); im = bpy.data.images.new('o', 2100, 1400); im.pixels = O.ravel(); im.filepath_raw = a[0]; im.file_format = 'PNG'; im.save()
import os
for p in L: os.remove(p)
