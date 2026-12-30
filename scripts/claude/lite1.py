"""부품 묶음 하나의 면을 줄이고, 표정을 옮기고, 원래 판의 색을 새 그림에 굽는다. blender -b --factory-startup -P lite1.py -- 묶음 이름표"""
import bpy, sys, math, json, pickle, time, numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
from mathutils import Vector
R = 'D:/ai-tools/queen-local3d-1229/'; at, tag = sys.argv[sys.argv.index('--') + 1:][:2]; CF = json.load(open(R + 'scripts/lite.json', encoding='utf-8')); G = CF[tag][at]; SZ = CF['size'][at]; T0 = time.time(); bpy.ops.wm.read_factory_settings(use_empty=True)
P = pickle.load(open(R + 'work/p/queen2.pkl', 'rb')); VI = np.load(R + 'work/lite/vis.npz'); S = 1 / 100.; C = bpy.context.scene.collection
def mesh(k, v, f):
    m = bpy.data.meshes.new(k); m.from_pydata((v * S).tolist(), [], np.asarray(f).tolist()); o = bpy.data.objects.new(k, m); C.objects.link(o); m.polygons.foreach_set('use_smooth', [True] * len(m.polygons)); return o
def emit(k, p):
    m = bpy.data.materials.new('H_' + k); m.use_nodes = True; T = m.node_tree; T.nodes.clear(); o = T.nodes.new('ShaderNodeOutputMaterial'); e = T.nodes.new('ShaderNodeEmission'); T.links.new(e.outputs[0], o.inputs[0])
    if p.get('img'): t = T.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(R + 'work/p/' + p['img'])
    else: t = T.nodes.new('ShaderNodeVertexColor'); t.layer_name = 'Col'
    T.links.new(t.outputs[0], e.inputs[0]); return m
def co(m): q = np.empty(len(m.vertices) * 3, 'f4'); m.vertices.foreach_get('co', q); return q.reshape(-1, 3).astype(float)
LO, HI, OUT = {}, {}, {}
for k, tgt in G.items():
    p = P[k]; f = np.asarray(p['f']); us, iv = np.unique(f, return_inverse=True); f = iv.reshape(-1, 3); v = p['v'][us]; vi = VI[k][us]; h = mesh('H_' + k, v, f); HI[k] = h
    if p.get('img'): h.data.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(p['uv'], 'f4').ravel())
    else: h.data.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.c_[np.asarray(p['c'])[us, :3], np.ones(len(us))].astype('f4').ravel())
    h.data.materials.append(emit(k, p)); keys = {a: (x - p['v'])[us] for a, x in (p.get('keys') or {}).items() if np.abs(x - p['v']).max() > 1e-4}; l = mesh(k, v, f); LO[k] = l; bpy.context.view_layer.objects.active = l
    if tgt < len(f):
        w = np.clip(vi / .35, 0, 1) * .85 + .15
        if k == 'Head':
            mv = np.zeros(len(v)); [np.maximum(mv, np.linalg.norm(x, axis=1), out=mv) for x in keys.values()]; ey = np.clip(mv / .6, 0, 1); fr = np.clip((-v[:, 1] - 5) / 25, 0, 1); w = np.clip(.06 + .3 * vi + .3 * fr * (vi > .05) + ey, 0, 1)
        g = l.vertex_groups.new(name='w')
        for q in range(21): i = np.where(np.round(w * 20) == q)[0]; g.add(i.tolist(), q / 20, 'REPLACE') if len(i) else 0
        lo_, hi_, r = 0, 1, tgt / len(f)
        d = l.modifiers.new('d', 'DECIMATE'); d.ratio = r; d.use_collapse_triangulate = True; d.vertex_group = 'w'; d.invert_vertex_group = bool(CF.get('inv', 0)); d.vertex_group_factor = CF['wf']; bpy.ops.object.modifier_apply(modifier='d'); l.vertex_groups.clear()
    lv = co(l.data); bv = BVHTree.FromPolygons((v * S).tolist(), f.tolist()); near = [bv.find_nearest(Vector(q)) for q in lv]; ti = np.array([n[2] for n in near]); pt = np.array([n[0] for n in near]); A, B_, D_ = (v[f[ti, i]] * S for i in range(3)); e1, e2, e0 = B_ - A, D_ - A, pt - A; d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1); b1, b2 = (e0 * e1).sum(1), (e0 * e2).sum(1); dn = np.maximum(d11 * d22 - d12 * d12, 1e-18); y = (d22 * b1 - d12 * b2) / dn; z = (d11 * b2 - d12 * b1) / dn; W = np.clip(np.c_[1 - y - z, y, z], 0, 1); W /= W.sum(1, keepdims=True)
    F = np.empty(len(l.data.polygons) * 3, 'i4'); l.data.polygons.foreach_get('vertices', F); F = F.reshape(-1, 3); vl = (vi[f[ti]] * W).sum(1); OUT[k] = dict(v=lv / S, f=F, keys={a: np.einsum('ij,ijk->ik', W, x[f[ti]]) for a, x in keys.items()}, bary=(us[f[ti]], W)); ar = np.linalg.norm(np.cross(lv[F[:, 1]] - lv[F[:, 0]], lv[F[:, 2]] - lv[F[:, 0]]), axis=1) / 2 / S / S; q = vl[F].mean(1) > .2
    print(at, k, len(f), '->', len(F), '벗어남 평균/최대 px', round(float(np.array([n[3] for n in near]).mean() / S), 2), round(float(np.array([n[3] for n in near]).max() / S), 1), '면 넓이 보이는/가린', round(float(ar[q].mean()), 1) if q.any() else 0, round(float(ar[~q].mean()), 1) if (~q).any() else 0, round(time.time() - T0, 1), flush=True)
# UV
bpy.ops.object.select_all(action='DESELECT')
for k, l in LO.items(): l.select_set(True); l.data.uv_layers.new(name='UVMap'); bpy.context.view_layer.objects.active = l
if list(LO) == ['Head']:
    l = LO['Head']; F = OUT['Head']['f']; v = OUT['Head']['v']; c = v[F].mean(1); bk = c[:, 1] > 8; sd = c[:, 0] > 0; E = {}
    for i, t in enumerate(F):
        for a, b in ((0, 1), (1, 2), (2, 0)): E.setdefault((min(t[a], t[b]), max(t[a], t[b])), []).append(i)
    sm = [len(E.get((min(e.vertices), max(e.vertices)), [])) == 2 and (lambda q: sd[q[0]] != sd[q[1]] and bk[q[0]] and bk[q[1]])(E[(min(e.vertices), max(e.vertices))]) for e in l.data.edges]; l.data.edges.foreach_set('use_seam', sm); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=6 / SZ); bpy.ops.object.mode_set(mode='OBJECT'); print('이음선', sum(sm))
else: bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=5 / SZ, area_weight=.3, scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT')
# 색 굽기
SC = bpy.context.scene; SC.render.engine = 'CYCLES'; SC.cycles.device = 'CPU'; SC.cycles.samples = 4; SC.cycles.max_bounces = 0; I = bpy.data.images.new('b', SZ, SZ, alpha=True); I.generated_color = (0, 0, 0, 0); m = bpy.data.materials.new('L'); m.use_nodes = True; t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = I; m.node_tree.nodes.active = t
for k, l in LO.items(): l.data.materials.clear(); l.data.materials.append(m)
for k, l in LO.items():
    for o in list(LO.values()) + list(HI.values()): o.hide_render = o not in (l, HI[k])
    bpy.ops.object.select_all(action='DESELECT'); HI[k].select_set(True); l.select_set(True); bpy.context.view_layer.objects.active = l; ex = 3.; bpy.ops.object.bake(type='EMIT', use_selected_to_active=True, cage_extrusion=ex * S, max_ray_distance=2.6 * ex * S, margin=0, use_clear=False)
    u = np.empty(len(l.data.loops) * 2, 'f4'); l.data.uv_layers[0].data.foreach_get('uv', u); OUT[k]['uv'] = u.reshape(-1, 3, 2)
a = np.empty(SZ * SZ * 4, 'f4'); I.pixels.foreach_get(a); a = a.reshape(SZ, SZ, 4)[::-1]; np.save(R + f'work/lite/{tag}_{at}.npy', (np.c_[a[..., :3].reshape(-1, 3), a[..., 3].ravel()].reshape(SZ, SZ, 4).clip(0, 1) * 255).round().astype('u1')); pickle.dump(OUT, open(R + f'work/lite/{tag}_{at}.pkl', 'wb')); print('끝', at, sum(len(o['f']) for o in OUT.values()), '덮인 비율', (a[..., 3] > .5).mean().round(2), round(time.time() - T0, 1))
