"""겹벽 모형에서 바깥에서 보이는 벽만 남긴다. blender -b --factory-startup -P outer.py -- 입력.npz(v,f) 출력.npz(keep: 점마다 바깥이면 참)"""
import sys, numpy as np, time
from mathutils.bvhtree import BVHTree
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; q = np.load(a[0]); v, f = q['v'], q['f']; t0 = time.time(); B = BVHTree.FromPolygons(v.tolist(), f.tolist()); n = np.zeros_like(v); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
for i in range(3): np.add.at(n, f[:, i], fn)
n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); free = np.zeros(len(v), bool); rng = np.random.default_rng(0); R = [np.zeros(3)] + [d / np.linalg.norm(d) * .8 for d in rng.normal(size=(9, 3))]
st = float(q['step']) if 'step' in q else 3e-4
for sg in ((1,) if 'sign' not in q else (float(q['sign']),)):
    for d in R:
        idx = np.where(~free)[0]
        for i in idx:
            k = n[i] * sg + d; o = v[i] + n[i] * sg * st
            if B.ray_cast(Vector(o), Vector(k))[0] is None: free[i] = True
        print('남은', (~free).sum(), round(time.time() - t0, 1), flush=True)
        if time.time() - t0 > 50: break
np.savez(a[1], keep=free)
