"""3D 파일을 같은 틀로 찍는다. 색(빛 없음)과 회색 모형 두 가지. 원본은 읽기만 한다.
blender -b --factory-startup -P shot.py -- 파일 출력머리 [위 자를 비율: 머리 뽑은 것은 1, 전신은 0] [얼굴 틀 가운데 높이] [얼굴 틀 높이]"""
import bpy, sys, math, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; src, out, head = a[0], a[1], int(a[2]) if len(a) > 2 else 0
if src.endswith('.blend'): bpy.ops.wm.open_mainfile(filepath=src)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for f in src.split(','): (bpy.ops.import_scene.gltf if f.endswith('.glb') else bpy.ops.import_scene.fbx)(filepath=f)
S = bpy.context.scene; ms = [o for o in S.objects if o.type == 'MESH' and not o.hide_render]; P = []; tri = 0
for o in ms:
    v = np.empty(len(o.data.vertices) * 3, 'f'); o.data.vertices.foreach_get('co', v); v = v.reshape(-1, 3); M = np.array(o.matrix_world); P.append(v @ M[:3, :3].T + M[:3, 3]); o.data.calc_loop_triangles(); tri += len(o.data.loop_triangles)
    ca = o.data.color_attributes
    if len(ca): ca.active_color = ca[0]; print('COLOR', ca[0].name, ca[0].domain, ca[0].data_type)
P = np.concatenate(P); lo, hi = Vector(P.min(0)), Vector(P.max(0)); d = hi - lo; m = (lo + hi) / 2; print('BOX', [round(x, 4) for x in lo], [round(x, 4) for x in hi], 'TRI', tri, 'MESH', len(ms))
S.render.engine = 'BLENDER_WORKBENCH'; h = S.display.shading; S.render.film_transparent = True; S.display.render_aa = '8'; S.view_settings.view_transform = 'Standard'; S.view_settings.look = 'None'
c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(c); S.camera = c; c.data.type = 'ORTHO'; c.data.clip_end = 100
vc = src.endswith('.glb') and any(len(o.data.color_attributes) for o in ms) and not any(i.type == 'TEX_IMAGE' for t in bpy.data.materials if t.node_tree for i in t.node_tree.nodes)
def mode(k):
    if k == 'c': h.light = 'FLAT'; h.color_type = 'VERTEX' if vc else 'TEXTURE'; h.show_cavity = False; h.show_shadows = False
    else: h.light = 'STUDIO'; h.color_type = 'SINGLE'; h.single_color = (.72, .70, .70); h.show_cavity = True; h.cavity_type = 'BOTH'
def shot(n, v, ctr, w, ht, res):
    S.render.resolution_y = res; S.render.resolution_x = round(res * w / ht); c.data.ortho_scale = max(w, ht); t = math.radians(v); c.location = ctr + Vector((math.sin(t), -math.cos(t), 0)) * 20; c.rotation_euler = (math.pi / 2, 0, t); S.render.filepath = f'{out}_{n}.png'; bpy.ops.render.render(write_still=True)
A = (('front', 0), ('quarter', 35), ('side', 90), ('back', 180))
for k in 'cg':
    mode(k)
    if head:
        for n, v in A: shot(f'{k}_{n}', v, m, max(d.x, d.z) * 1.06, max(d.x, d.z) * 1.06, 900)
    else:
        for n, v in A: shot(f'{k}_{n}', v, m, max(d.z * .8, d.x * 1.03), d.z * 1.04, 1100)
        f = Vector((m.x, m.y, hi.z - d.z * .13))
        for n, v in A[:3]: shot(f'{k}_f{n}', v, f, d.z * .30, d.z * .28, 900)
