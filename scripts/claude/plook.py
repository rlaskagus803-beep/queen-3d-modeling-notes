"""구운 부품을 찍어 본다. blender -b --factory-startup -P plook.py -- 출력.png 이름... """
import bpy, sys, math, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; ZOOM = [x for x in a if x.startswith('z=')]; a = [x for x in a if not x.startswith('z=')]; R = 'D:/ai-tools/queen-local3d-1229/work/p/'; bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; lo, hi = np.full(3, 9.), np.full(3, -9.)
for k in a[1:]:
    q = np.load(R + k + '.npz'); m = bpy.data.meshes.new(k); m.from_pydata(q['v'].tolist(), [], q['f'].tolist()); o = bpy.data.objects.new(k, m); S.collection.objects.link(o); u = m.uv_layers.new(name='UV'); u.data.foreach_set('uv', q['uv'].astype('f').ravel()); m.polygons.foreach_set('use_smooth', [True] * len(m.polygons)); t = bpy.data.materials.new(k); t.use_nodes = True; n = t.node_tree.nodes.new('ShaderNodeTexImage'); n.image = bpy.data.images.load(R + k + '.png'); t.node_tree.links.new(n.outputs[0], t.node_tree.nodes['Principled BSDF'].inputs[0]); t.node_tree.nodes.active = n; m.materials.append(t); lo, hi = np.minimum(lo, q['v'].min(0)), np.maximum(hi, q['v'].max(0))
S.render.engine = 'BLENDER_WORKBENCH'; h = S.display.shading; S.display.render_aa = '8'; S.view_settings.view_transform = 'Standard'; S.world = bpy.data.worlds.new('w'); S.world.color = (.75, .75, .77); c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(c); S.camera = c; c.data.type = 'ORTHO'; c.data.clip_end = 100; Z = 760; S.render.resolution_x = S.render.resolution_y = Z; ctr = Vector((lo + hi) / 2); c.data.ortho_scale = max(hi - lo) * 1.03; rows = []
if ZOOM: q = [float(x) for x in ZOOM[0][2:].split(',')]; ctr = Vector((q[0], 0, q[1])); c.data.ortho_scale = q[2]; Z = 900; S.render.resolution_x = S.render.resolution_y = Z
for mode in 'cg':
    h.light = 'FLAT' if mode == 'c' else 'STUDIO'; h.color_type = 'TEXTURE' if mode == 'c' else 'SINGLE'; h.single_color = (.72, .7, .7); r = []
    for t in (0, 40, 90, 180): t = math.radians(t); c.location = ctr + Vector((math.sin(t), -math.cos(t), 0)) * 10; c.rotation_euler = (math.pi / 2, 0, t); S.render.filepath = R + '_x_%s.png' % a[0].split('/')[-1][:-4]; bpy.ops.render.render(write_still=True); i = bpy.data.images.load(S.render.filepath, check_existing=False); r.append(np.array(i.pixels[:]).reshape(Z, Z, 4)); bpy.data.images.remove(i)
    rows.append(np.hstack(r))
A = np.vstack(rows[::-1]); A = A[:, :]; im = bpy.data.images.new('o', A.shape[1], A.shape[0]); im.pixels = A.ravel(); im.filepath_raw = a[0]; im.file_format = 'PNG'; im.save()
