"""속이 엉킨 파츠를 속이 찬 한 겹 겉면으로 다시 만든다. blender -b --factory-startup -P pt_solid.py -- 입력.glb 출력.npz [칸] [두께]
바깥에서 닿는 빈칸을 찾고(틈은 두께만큼 메움) 그 경계를 면으로 만든다. 색은 가장 가까운 점에서 가져온다."""
import sys, numpy as np; R = 'D:/ai-tools/queen-local3d-1229/'; sys.path.insert(0, R + 'scripts'); sys.dont_write_bytecode = True; import glb, openvdb as vdb
a = sys.argv[sys.argv.index('--') + 1:]; h = float(a[2]) if len(a) > 2 else 2.4; t = float(a[3]) if len(a) > 3 else 5.
N = np.load(R + a[0]) if a[0].endswith('.npz') else None
if N is None: v, f, c, _ = glb.load(R + a[0]); v = np.asarray(v, 'f8') * 1000; cv = v
else: v, f, c, cv = N['v'].astype('f8'), N['f'], N['c_'], N['v_']
p = np.concatenate([v[np.unique(f)]] + [v[f] .transpose(0, 2, 1) @ np.array(w) for w in ((1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6))]).astype('f4'); lo = p.min(0) - 14; G = np.ceil((p.max(0) + 14 - lo) / h).astype(int); i = ((p - lo) / h).astype(int); O = np.zeros(G, bool); O[tuple(i.T)] = True
def dt(m, r):  # 켜진 칸까지의 거리(r칸까지만), 분리해서 계산
    d = np.where(m, 0, 1e6).astype('f4')
    for ax in range(3):
        b = d.copy()
        for k in range(1, r + 1):
            s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[ax] = slice(k, None); s1[ax] = slice(None, -k); np.minimum(b[tuple(s0)], d[tuple(s1)] + k * k, out=b[tuple(s0)]); np.minimum(b[tuple(s1)], d[tuple(s0)] + k * k, out=b[tuple(s1)])
        d = b
    return np.sqrt(np.minimum(d, 1e4))
r = int(np.ceil(t / h)) + 2; D = dt(O, r); wall = D <= t / h; out = np.zeros(G, bool); out[0] = out[-1] = True; out[:, 0] = out[:, -1] = True; out[..., 0] = out[..., -1] = True; free = ~wall
for it in range(4000):
    n = out.copy(); n[1:] |= out[:-1]; n[:-1] |= out[1:]; n[:, 1:] |= out[:, :-1]; n[:, :-1] |= out[:, 1:]; n[..., 1:] |= out[..., :-1]; n[..., :-1] |= out[..., 1:]; n &= free
    if it % 10 == 9 and n.sum() == out.sum(): break
    out = n
out2 = dt(out, r); S = np.where(out, -1, 1) * 0. + (out2 - t / h)  # 바깥에서 두께만큼 들어간 곳이 겉면
g = vdb.FloatGrid(); B_ = float(np.float32(t / h)); g.background = B_; g.copyFromArray(np.clip(-S, -3, B_).astype('f4')); q, qd = g.convertToQuads(0.); q = q * h + lo + h / 2; qd = qd[:, ::-1].astype(int); F = np.concatenate([qd[:, [0, 1, 2]], qd[:, [0, 2, 3]]])
from mathutils.kdtree import KDTree
e = q[F]; vol = np.einsum('ij,ij->i', e[:, 0], np.cross(e[:, 1], e[:, 2])).sum() / 6
if vol < 0: F = F[:, ::-1]
np.savez(R + a[1], v=q, f=F, v_=cv, c_=c[:, :3]); print('한 겹으로', len(f), '->', len(F), '부피', round(vol), '칸', G, '바깥 찾기', it)
