"""뽑은 GLB에서 바깥벽만 남기고, 조금 매끈하게 하고, 면을 줄이고, 그림 붙일 자리(UV)를 편다.
blender -b --factory-startup -P bl_part.py -- 입력.glb 출력머리 목표면수 [매끈하게 횟수]"""
import bpy, sys, time, numpy as np, math
from mathutils.bvhtree import BVHTree
from mathutils import Vector
sys.path.insert(0, 'D:/ai-tools/queen-local3d-1229/scripts'); sys.dont_write_bytecode = True; import glb
a = sys.argv[sys.argv.index('--') + 1:]; v, f, c, _ = glb.load(a[0]); c = c[:, :3].astype('f8'); N_ = int(a[2]); IT = int(a[3]) if len(a) > 3 else 6; n = len(v); t0 = time.time()
def nor(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); o = np.zeros_like(v)
    for i in range(3): np.add.at(o, f[:, i], fn)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
B = BVHTree.FromPolygons(v.tolist(), f.tolist()); nr = nor(v, f); free = np.zeros(n, bool); rng = np.random.default_rng(0); R = [np.zeros(3)] + [d / np.linalg.norm(d) * .85 for d in rng.normal(size=(11, 3))]
for d in R:
    K = nr + d; o = v + nr * 3e-4
    for i in np.where(~free)[0]:
        if B.ray_cast(o[i], K[i])[0] is None: free[i] = True
    if time.time() - t0 > 45: break
E = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; deg = np.bincount(E.ravel(), minlength=n).astype(float); k = free.astype(float)
def avg(x):
    o = np.zeros_like(x); np.add.at(o, E[:, 0], x[E[:, 1]]); np.add.at(o, E[:, 1], x[E[:, 0]]); return (o.T / np.maximum(deg, 1)).T
for i in range(12): k = .5 * k + .5 * avg(k)
if a[1].split('/')[-1][:4] == 'hair' and a[1][-3:] != 'bun':  # 회색 머리통을 뺀다
    g_ = np.clip(c, 0, 1) ** (1 / 2.2); q = ((g_[:, 0] - g_[:, 2]) > .1).astype(float)
    for i in range(6): q = .5 * q + .5 * avg(q)
    k = k * (q > .5); print('머리통으로 본 점', (q <= .5).mean().round(3))
F = f[(k > .45)[f].all(1)]; lab = np.arange(n)
for _ in range(400):  # 덩어리 나누기
    m = np.minimum(lab[F[:, 0]], np.minimum(lab[F[:, 1]], lab[F[:, 2]])); old = lab.copy()
    for i in range(3): np.minimum.at(lab, F[:, i], m)
    lab = lab[lab]
    if (lab == old).all(): break
ct = np.bincount(lab[F[:, 0]], minlength=n); F = F[ct[lab[F[:, 0]]] > 400]; use = np.unique(F); mp = -np.ones(n, 'i8'); mp[use] = np.arange(len(use)); v, f, c = v[use], mp[F], c[use]; print('바깥벽', len(use), '/', n, '면', len(f), round(time.time() - t0, 1), '초', flush=True)
E = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; n = len(v); deg = np.bincount(E.ravel(), minlength=n).astype(float); v0 = v.copy()
for i in range(IT): v = v + .5 * (avg(v) - v); v = v - .52 * (avg(v) - v)
nm = a[1].split('/')[-1]; g22 = np.clip(c, 0, 1) ** (1 / 2.2); skin = np.clip((g22[:, 0] - .72) / .1, 0, 1) * np.clip((g22[:, 1] - .42) / .1, 0, 1) * np.clip((.45 - (g22[:, 0] - g22[:, 2])) / .1, 0, 1)
es = np.sort(E, 1); ky = es[:, 0].astype('i8') * n + es[:, 1]; uq, ct_ = np.unique(ky, return_counts=True); bd = np.zeros(n); u1 = uq[ct_ == 1]; bd[u1 // n] = 1; bd[u1 % n] = 1
for _ in range(3): bd = np.maximum(bd, (avg(bd) > .05) * 1.)
def taubin(w, it, lam=.5, mu=-.52):
    global v
    w = w * (1 - bd)
    for _ in range(6): w = np.minimum(w, avg(w)) if _ < 3 else avg(w)
    w = w[:, None]
    for i in range(it): v = v + lam * w * (avg(v) - v); v = v + mu * w * (avg(v) - v)
if nm in ('torso', 'body', 'body7'): taubin(skin, 120)  # 각진 피부를 부피는 그대로 두고 편다
if nm == 'torso':  # 등에 생긴 굴곡을 편다
    q = nor(v, f); w = np.clip((q[:, 1] - .15) / .3, 0, 1) * np.clip((.27 - np.abs(v[:, 0])) / .05, 0, 1) * (v[:, 1] > 0) * np.clip((.13 - v[:, 2]) / .05, 0, 1)
    taubin(w, 70)
print('민 거리', np.linalg.norm(v - v0, axis=1).mean().round(5)); np.savez(a[1] + '_dense.npz', v=v, f=f, c=c, n=nor(v, f))
bpy.ops.wm.read_factory_settings(use_empty=True); m = bpy.data.meshes.new('m'); m.from_pydata(v.tolist(), [], f.tolist()); o = bpy.data.objects.new('m', m); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.objects.active = o; o.select_set(True)
d = o.modifiers.new('d', 'DECIMATE'); d.ratio = min(1, N_ / len(f)); d.use_collapse_triangulate = True; bpy.ops.object.modifier_apply(modifier='d'); print('면 줄임', len(m.polygons), round(time.time() - t0, 1), flush=True)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(72), island_margin=.0006, area_weight=.4, scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT')
m = o.data; L = np.empty(len(m.loops), 'i4'); m.loops.foreach_get('vertex_index', L); U = np.empty(len(m.loops) * 2, 'f4'); m.uv_layers.active.data.foreach_get('uv', U); V = np.empty(len(m.vertices) * 3, 'f4'); m.vertices.foreach_get('co', V); assert len(L) == 3 * len(m.polygons)
np.savez(a[1] + '_low.npz', v=V.reshape(-1, 3), f=L.reshape(-1, 3), uv=U.reshape(-1, 3, 2)); print('끝', round(time.time() - t0, 1))
