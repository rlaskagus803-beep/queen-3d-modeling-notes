"""머리카락 속에 완전히 갇혀 어느 방향에서도 안 보이는 면을 찾는다(모든 방향 500곳으로 광선). 결과 work/f/hid.npz. 보일 수 있는 면은 건드리지 않는다."""
import pickle, numpy as np, math; from mathutils import Vector; from mathutils.bvhtree import BVHTree
R = 'D:/ai-tools/queen-local3d-1229/work/f/'; O = pickle.load(open(R + 'asm.pkl', 'rb')); V, F, n = [], [], 0
for k, p in O.items(): V.append(np.asarray(p['v'])); F.append(np.asarray(p['f']) + n); n += len(p['v'])
T = BVHTree.FromPolygons(np.concatenate(V).tolist(), np.concatenate(F).tolist(), all_triangles=True); g = (1 + 5 ** .5) / 2; D = [Vector((math.cos(2 * math.pi * i / g) * math.sqrt(1 - z * z), math.sin(2 * math.pi * i / g) * math.sqrt(1 - z * z), z)) for i in range(500) for z in [1 - (2 * i + 1) / 500]]; out = {}
for k in ('HairBack', 'Bangs', 'Bun_L', 'Bun_R', 'Pearls'):  # 얼굴은 빼지 않는다: 눈을 감을 때 내려오는 눈꺼풀이 평소에는 숨어 있다:
    p = O[k]; v = np.asarray(p['v']); f = np.asarray(p['f']); e = v[f]; hid = np.zeros(len(f), bool); N = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    cand = np.nonzero(e[:, :, 2].min(1) > (-215 if k != 'Head' else -150))[0]
    for i in cand:
        ok = True
        for w in ((1 / 3, 1 / 3, 1 / 3), (.86, .07, .07), (.07, .86, .07), (.07, .07, .86)):
            c = w[0] * e[i, 0] + w[1] * e[i, 1] + w[2] * e[i, 2]
            for s in (.04, -.04):
                q = Vector(c + N[i] * s)
                for d in D:
                    if d.dot(Vector(N[i])) * s <= 0: continue
                    if T.ray_cast(q, d)[0] is None: ok = False; break
                if not ok: break
            if not ok: break
        hid[i] = ok
    out[k] = hid; print(k, len(f), '안 보이는 면', int(hid.sum()), flush=True)
np.savez(R + 'hid.npz', **out)
