"""부품 묶음 하나의 면을 줄이고, 표정을 옮기고, 원래 판의 색을 새 그림에 굽는다. blender -b --factory-startup -P v3e.py -- 묶음"""
import bpy, sys, math, json, pickle, time, numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
from mathutils import Vector
R = 'D:/ai-tools/queen-local3d-1229/'; at = sys.argv[sys.argv.index('--') + 1]; tag = 'v3'; CF = json.load(open(R + 'scripts/v3.json', encoding='utf-8')); G = CF['tgt'][at]; SZ = CF['size'][at]; T0 = time.time(); bpy.ops.wm.read_factory_settings(use_empty=True)
P = pickle.load(open(R + 'work/v3/hi.pkl', 'rb')); Q = pickle.load(open(R + 'work/p/queen2.pkl', 'rb')); VI = {k: p['vis'] for k, p in P.items()}; S = 1 / 100.; C = bpy.context.scene.collection
def mesh(k, v, f):
    m = bpy.data.meshes.new(k); f = np.asarray(f, 'i4'); m.vertices.add(len(v)); m.vertices.foreach_set('co', (v * S).astype('f4').ravel()); m.loops.add(f.size); m.loops.foreach_set('vertex_index', f.ravel()); m.polygons.add(len(f)); m.polygons.foreach_set('loop_start', np.arange(0, f.size, 3, 'i4')); m.polygons.foreach_set('loop_total', np.full(len(f), 3, 'i4')); m.update(calc_edges=True); o = bpy.data.objects.new(k, m); C.objects.link(o); m.polygons.foreach_set('use_smooth', [True] * len(m.polygons)); return o
def emit(k, p):
    m = bpy.data.materials.new('H_' + k); m.use_nodes = True; T = m.node_tree; T.nodes.clear(); o = T.nodes.new('ShaderNodeOutputMaterial'); e = T.nodes.new('ShaderNodeEmission'); T.links.new(e.outputs[0], o.inputs[0])
    if p.get('img'): t = T.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(p['img'] if ':' in p['img'] else R + 'work/p/' + p['img'])
    else: t = T.nodes.new('ShaderNodeVertexColor'); t.layer_name = 'Col'
    T.links.new(t.outputs[0], e.inputs[0]); return m
def co(m): q = np.empty(len(m.vertices) * 3, 'f4'); m.vertices.foreach_get('co', q); return q.reshape(-1, 3).astype(float)
def curv(v, f):
    """많이 굽은 곳 1, 평평한 곳 0"""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); o = np.zeros_like(v); ct = np.bincount(f.ravel(), minlength=len(v)); [np.add.at(o, f[:, i], n) for i in range(3)]
    for _ in range(6): t = o[f].sum(1); o = np.zeros_like(o); [np.add.at(o, f[:, i], t) for i in range(3)]; o /= np.maximum(ct, 1)[:, None]; o /= 1
    q = np.zeros_like(v); [np.add.at(q, f[:, i], n) for i in range(3)]; q = np.linalg.norm(o, axis=1) / (np.maximum(ct, 1) * 0 + np.quantile(np.linalg.norm(o, axis=1), .9)); return np.clip((1 - q) / .25, 0, 1)
LO, HI, OUT = {}, {}, {}
for k, tgt in G.items():
    p = P[k]; f = np.asarray(p['f'])
    if k in ('hairA', 'Bun_L', 'Head'):  # 머리카락 뭉치 속만 뺀다. 몸, 다리, 옷, 손, 뒷머리는 절대 지우지 않는다(제작자 12-29)
        q = VI[k] > 0
        for _ in range(CF['keep_ring']): t = q[f].any(1); q[f[t]] = True
        n0 = len(f); f = f[q[f].all(1)]; print(k, '안 보여서 뺀 면', n0 - len(f), '/', n0)
    us, iv = np.unique(f, return_inverse=True); f = iv.reshape(-1, 3); v = p['v'][us]; vi = VI[k][us]; h = mesh('H_' + k, v, f); HI[k] = h
    if p.get('img'): h.data.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(p['uv'], 'f4').ravel())
    else: h.data.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.c_[np.asarray(p['c'])[us, :3], np.ones(len(us))].astype('f4').ravel())
    h.data.materials.append(emit(k, p)); h.data.color_attributes.new('Ov', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.repeat(p['ov'][us][:, None], 4, 1).astype('f4').ravel()) if 'ov' in p else None; keys = {a: (x - p['v'])[us] for a, x in (p.get('keys') or {}).items() if np.abs(x - p['v']).max() > 1e-4}; l = mesh(k, v, f); LO[k] = l; bpy.context.view_layer.objects.active = l
    small = k in ('Earrings', 'Buttons', 'Curls', 'Crown')
    if tgt < len(f):
        w = np.clip(vi / .3, 0, 1); w = w * w * (3 - 2 * w) * .72 + .2
        if k == 'Body': knee = (np.abs(v[:, 0]) < 90) & (v[:, 2] < -770) & (v[:, 2] > -960) & (v[:, 1] < 60); w = np.where(knee, 1, w * .85); cw = curv(v, f); w = w * (.45 + .55 * cw)
        if k in ('Torso', 'hairB', 'hairA'): w = w * (.45 + .55 * curv(v, f)); w = np.where((k == 'Torso') & (v[:, 1] < -30) & (np.abs(v[:, 0] + 3) < 95) & (v[:, 2] < -290) & (v[:, 2] > -440), np.maximum(w, .7), w)
        if k == 'Head':
            mv = np.zeros(len(v)); [np.maximum(mv, np.linalg.norm(x, axis=1), out=mv) for x in keys.values()]; ey = np.clip(mv / .6, 0, 1); fr = np.clip((-v[:, 1] - 5) / 25, 0, 1); w = np.clip(.06 + .3 * vi + .3 * fr * (vi > .05) + ey, 0, 1)
        if k == 'Torso': g_ = np.clip(p['c'][us, :3], 0, 1) ** (1 / 2.2); rs = np.hypot(v[:, 0] + 2, v[:, 2] + 270) < 44; w = np.where((g_[:, 0] > .7) & (g_[:, 1] > .5) & (g_[:, 2] > .45) & (vi > .1), np.maximum(w, .6), w); w = np.where(rs & (v[:, 1] < -40) & (vi > .05), .94, w * .8); print('장미 점', rs.sum())
        if k in ('Torso', 'Body', 'hairB', 'hairA'): w = np.where(vi < .01, .05, w)  # 안 보이는 속은 남기되 성글게
        w = np.clip(w, .05, .94); g = l.vertex_groups.new(name='w')
        for q in range(21): i = np.where(np.round(w * 20) == q)[0]; g.add(i.tolist(), q / 20, 'REPLACE') if len(i) else 0
        r = tgt / len(f)
        d = l.modifiers.new('d', 'DECIMATE'); d.ratio = r; d.use_collapse_triangulate = True; d.vertex_group = '' if small else 'w'; d.invert_vertex_group = not small; d.vertex_group_factor = CF['wf']; bpy.ops.object.modifier_apply(modifier='d'); l.vertex_groups.clear()
    lv = co(l.data); bv = BVHTree.FromPolygons((v * S).tolist(), f.tolist()); near = [bv.find_nearest(Vector(q)) for q in lv]; ti = np.array([n[2] for n in near]); pt = np.array([n[0] for n in near]); A, B_, D_ = (v[f[ti, i]] * S for i in range(3)); e1, e2, e0 = B_ - A, D_ - A, pt - A; d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1); b1, b2 = (e0 * e1).sum(1), (e0 * e2).sum(1); dn = np.maximum(d11 * d22 - d12 * d12, 1e-18); y = (d22 * b1 - d12 * b2) / dn; z = (d11 * b2 - d12 * b1) / dn; W = np.clip(np.c_[1 - y - z, y, z], 0, 1); W /= W.sum(1, keepdims=True)
    hn = np.zeros((len(v), 3)); fn_ = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); [np.add.at(hn, f[:, i], fn_) for i in range(3)]; hn /= np.maximum(np.linalg.norm(hn, axis=1, keepdims=True), 1e-12); ln = np.einsum('ij,ijk->ik', W, hn[f[ti]]); ln /= np.maximum(np.linalg.norm(ln, axis=1, keepdims=True), 1e-9)
    F = np.empty(len(l.data.polygons) * 3, 'i4'); l.data.polygons.foreach_get('vertices', F); F = F.reshape(-1, 3); vl = (vi[f[ti]] * W).sum(1); IF = CF['infl'].get(k, 0); OUT[k] = dict(v=lv / S + ln * IF, nr=ln, f=F, keys={a: np.einsum('ij,ijk->ik', W, x[f[ti]]) for a, x in keys.items()}, bary=(us[f[ti]], W)); ar = np.linalg.norm(np.cross(lv[F[:, 1]] - lv[F[:, 0]], lv[F[:, 2]] - lv[F[:, 0]]), axis=1) / 2 / S / S; q = vl[F].mean(1) > .2
    print(at, k, len(f), '->', len(F), '벗어남 평균/최대 px', round(float(np.array([n[3] for n in near]).mean() / S), 2), round(float(np.array([n[3] for n in near]).max() / S), 1), '면 넓이 보이는/가린', round(float(ar[q].mean()), 1) if q.any() else 0, round(float(ar[~q].mean()), 1) if (~q).any() else 0, round(time.time() - T0, 1), flush=True)
# UV
bpy.ops.object.select_all(action='DESELECT')
for k, l in LO.items(): l.select_set(True); l.data.uv_layers.new(name='UVMap'); bpy.context.view_layer.objects.active = l
if list(LO) == ['Head']:
    l = LO['Head']; F = OUT['Head']['f']; v = OUT['Head']['v']; c = v[F].mean(1); bk = c[:, 1] > 8; sd = c[:, 0] > 0; E = {}
    for i, t in enumerate(F):
        for a, b in ((0, 1), (1, 2), (2, 0)): E.setdefault((min(t[a], t[b]), max(t[a], t[b])), []).append(i)
    sm = [len(E.get((min(e.vertices), max(e.vertices)), [])) == 2 and bool((lambda q: sd[q[0]] != sd[q[1]] and bk[q[0]] and bk[q[1]])(E[(min(e.vertices), max(e.vertices))])) for e in l.data.edges]; l.data.edges.foreach_set('use_seam', sm); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=6 / SZ); bpy.ops.object.mode_set(mode='OBJECT'); print('이음선', sum(sm))
elif at in ('body', 'torso', 'hair'):
    sys.dont_write_bytecode = True; sys.path.insert(0, R + 'scripts'); import chart; ofs = 0.
    for k, l in LO.items(): ch, uv = chart.charts(OUT[k]['v'], OUT[k]['f'], CF['chart']); print('조각', k, ch.max() + 1); uv[..., 0] += ofs; ofs = uv[..., 0].max() + 5; l.data.uv_layers[0].data.foreach_set('uv', (uv / 4000).astype('f4').ravel())
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method='ADD', margin=1.6 / SZ, shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT'); print('조각 담기', round(time.time() - T0, 1))
else: bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=2 / SZ, area_weight=.3, scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT')
if at in ('body', 'torso', 'hair'):
    for k, l in LO.items(): u = np.empty(len(l.data.loops) * 2, 'f4'); l.data.uv_layers[0].data.foreach_get('uv', u); OUT[k]['uv'] = u.reshape(-1, 3, 2)
    pickle.dump(OUT, open(R + f'work/v3/{at}.pkl', 'wb')); print('끝', at, sum(len(o['f']) for o in OUT.values()), round(time.time() - T0, 1)); sys.exit()
# 색 굽기: 바탕색, 원화 색을 얹을 자리, v2의 원화 색
SC = bpy.context.scene; SC.render.engine = 'CYCLES'; SC.cycles.device = 'CPU'; SC.cycles.samples = 4; SC.cycles.max_bounces = 0; m = bpy.data.materials.new('L'); m.use_nodes = True; t = m.node_tree.nodes.new('ShaderNodeTexImage'); m.node_tree.nodes.active = t; IM = {}
for n in ('base', 'mask', 'art'): IM[n] = bpy.data.images.new(n, SZ, SZ, alpha=True, float_buffer=n == 'mask'); IM[n].generated_color = (0, 0, 0, 0)
for k, l in LO.items(): l.data.materials.clear(); l.data.materials.append(m)
AW, AH = bpy.data.images.load(R + 'ref/queen_original.png').size
EX = CF['cage'][at]
def bake(l, h, im, ex, mx):
    for o in bpy.data.objects: o.hide_render = o not in (l, h)
    t.image = im; bpy.ops.object.select_all(action='DESELECT'); h.select_set(True); l.select_set(True); bpy.context.view_layer.objects.active = l; bpy.ops.object.bake(type='EMIT', use_selected_to_active=True, cage_extrusion=ex * S, max_ray_distance=mx * S, margin=0, use_clear=False)
for k, l in LO.items():
    bake(l, HI[k], IM['base'], EX, 2.4 * EX)
    if False:
        mt = HI[k].data.materials[0]; vc = next(n for n in mt.node_tree.nodes if n.type == 'VERTEX_COLOR'); vc.layer_name = 'Ov'; bake(l, HI[k], IM['mask'], EX, 2.4 * EX); h = HI[k]; f = np.empty(len(h.data.loops), 'i4'); h.data.loops.foreach_get('vertex_index', f); q = co(h.data)[f] / S; h.data.uv_layers.new(name='UVMap').data.foreach_set('uv', np.c_[(q[:, 0] + 422.6) / AW, 1 + q[:, 2] / AH].astype('f4').ravel()); h.data.materials[0] = emit('S' + k, dict(img=R + 'ref/queen_original.png')); bake(l, h, IM['art'], EX, 2.4 * EX)
    u = np.empty(len(l.data.loops) * 2, 'f4'); l.data.uv_layers[0].data.foreach_get('uv', u); OUT[k]['uv'] = u.reshape(-1, 3, 2)
def px(im): a = np.empty(SZ * SZ * 4, 'f4'); im.pixels.foreach_get(a); return a.reshape(SZ, SZ, 4)[::-1]
a = px(IM['base']); w = (px(IM['mask'])[..., :1] * (px(IM['art'])[..., 3:] > .99)).clip(0, 1); rgb = a[..., :3] * (1 - w) + px(IM['art'])[..., :3] * w; np.save(R + f'work/v3/{at}.npy', (np.concatenate([rgb, a[..., 3:]], -1).clip(0, 1) * 255).round().astype('u1')); pickle.dump(OUT, open(R + f'work/v3/{at}.pkl', 'wb')); print('끝', at, sum(len(o['f']) for o in OUT.values()), '덮인 비율', (a[..., 3] > .5).mean().round(2), '원화 색', (w > .5).mean().round(3), round(time.time() - T0, 1))
