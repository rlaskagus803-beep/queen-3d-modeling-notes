"""겹친 자리가 없는 UV를 다시 만든다. blender -b --factory-startup -P bl_uv.py -- work/p/이름_low.npz"""
import bpy, sys, math, time, numpy as np
a = sys.argv[sys.argv.index('--') + 1:]; t0 = time.time(); D = np.load(a[0]); v, f = D['v'], D['f']; bpy.ops.wm.read_factory_settings(use_empty=True); m = bpy.data.meshes.new('m'); m.from_pydata(v.tolist(), [], f.tolist()); o = bpy.data.objects.new('o', m); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.objects.active = o; o.select_set(True); m.uv_layers.new(name='UV'); assert len(m.polygons) == len(f)
def uvs(): U = np.empty(len(m.loops) * 2, 'f4'); m.uv_layers.active.data.foreach_get('uv', U); return U.reshape(-1, 3, 2).astype('f8')
def sel(k): m.polygons.foreach_set('select', k); m.update()
def over(U, S=4096):
    """같은 픽셀을 두 면이 쓰는 곳에서 나중 면들을 고른다"""
    P = U * S; lo = np.floor(P.min(1)).astype(int); wh = np.ceil(P.max(1)).astype(int) - lo + 1; A, B, C = P[:, 0], P[:, 1], P[:, 2]; dt = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1]); K = wh.max(1); own = np.full((S + 2) ** 2, -1, 'i4'); bad = np.zeros(len(U), bool); rec = []
    for l0, l1 in ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 4096)):
        ids = np.where((K > l0) & (K <= l1) & (np.abs(dt) > 1e-9))[0]
        if not len(ids): continue
        k = int(K[ids].max()); gy, gx = np.mgrid[:k, :k]; gx, gy = gx.ravel(), gy.ravel(); ch = max(1, int(3e6 // (k * k)))
        for z in range(0, len(ids), ch):
            q = ids[z:z + ch]; X = lo[q, 0][:, None] + gx; Y = lo[q, 1][:, None] + gy; fx, fy = X + .5 - A[q, 0][:, None], Y + .5 - A[q, 1][:, None]; d = dt[q][:, None]; s = (fx * (C[q, 1] - A[q, 1])[:, None] - fy * (C[q, 0] - A[q, 0])[:, None]) / d; t = (fy * (B[q, 0] - A[q, 0])[:, None] - fx * (B[q, 1] - A[q, 1])[:, None]) / d; r, c = np.where((s > .01) & (t > .01) & (s + t < .99)); rec.append((X[r, c] * (S + 2) + Y[r, c], q[r]))
    k = np.concatenate([x[0] for x in rec]); p = np.concatenate([x[1] for x in rec]); o_ = np.lexsort((p, k)); k, p = k[o_], p[o_]; d = np.where(k[1:] == k[:-1])[0]; bad[p[d + 1]] = True; return bad, len(d), len(k)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=.0006, area_weight=.3, scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT')
for i in range(4):
    b, n1, n2 = over(uvs()); print('겹친 픽셀', n1, '/', n2, '면', b.sum(), round(time.time() - t0, 1), flush=True)
    if n1 < 40: break
    sel(b); bpy.context.tool_settings.mesh_select_mode = (False, False, True); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.uv.smart_project(angle_limit=math.radians(40), island_margin=.0006, scale_to_bounds=False); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(rotate=False, margin=.0006, margin_method='FRACTION', shape_method='AABB'); bpy.ops.object.mode_set(mode='OBJECT')
U = uvs(); L = np.empty(len(m.loops), 'i4'); m.loops.foreach_get('vertex_index', L); assert (L.reshape(-1, 3) == f).all(); print('범위', U.min(), U.max(), '쓴 넓이', (np.abs(np.cross(U[:, 1] - U[:, 0], U[:, 2] - U[:, 0])).sum() / 2).round(3)); np.savez(a[0], v=v, f=f, uv=U.astype('f4')); print('끝', round(time.time() - t0, 1))
