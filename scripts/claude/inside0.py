"""처음 뽑은 몸에서, 안 보인다고 지웠던 면(다리 뒤, 옷 안쪽)을 다시 찾는다. 밖과 이어진 빈 곳에 닿은 면만 되살린다."""
import json, sys, time, pickle, numpy as np, scipy.ndimage as N; sys.path.insert(0, 'scripts'); sys.dont_write_bytecode = True; import glb
from scipy.spatial import cKDTree; import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components as cc
t0 = time.time(); A = json.load(open('work/p/asm.json')); s, of = np.array(A['body7'][0]), np.array(A['body7'][1]); v, f, c, _ = glb.load('work/pixalmv_body_7_1536.glb'); v = v * s + of; c = c[:, :3].astype('f4'); print('배율', s, '범위', v.min(0).round(), v.max(0).round())
fc = v[f].mean(1); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12); el = np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1); print('모서리 길이', np.quantile(el, [.5, .95, .999]).round(2))
h = 1.5; lo = v.min(0) - 8; dm = ((v.max(0) + 8 - lo) / h).astype(int) + 1; B = np.zeros(dm, bool); ix = lambda p: tuple(((p - lo) / h).astype(int).T)
for w in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (.33, .33, .34), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (.66, .17, .17), (.17, .66, .17), (.17, .17, .66)): B[ix(np.einsum('i,jik->jk', np.array(w), v[f]))] = True
L, n = N.label(~B); ext = L == L[0, 0, 0]; print('칸', dm, '빈 덩어리', n, '밖', ext.mean().round(3), round(time.time() - t0, 1))
near = N.binary_dilation(ext, iterations=1); q = np.zeros(len(f), bool)
for d in (1.6, 2.6): q |= ext[ix(fc + fn * d)]
print('밖에 닿은 면', q.mean().round(3), len(f))
D = np.load('work/p/body7_dense.npz'); dv = D['v'] * s + of; df = D['f']; dn = np.cross(dv[df[:, 1]] - dv[df[:, 0]], dv[df[:, 2]] - dv[df[:, 0]]); dn /= np.maximum(np.linalg.norm(dn, axis=1, keepdims=True), 1e-12); dc = dv[df].mean(1); print('쓰던 면', len(df)); T = cKDTree(np.c_[dc, dn * 6]); dd, _ = T.query(np.c_[fc, fn * 6], distance_upper_bound=9, workers=6); rep = dd < 4.2
x = q & ~rep; print('되살릴 후보', x.sum(), '이미 있는 것', (q & rep).sum(), round(time.time() - t0, 1))
# 가장자리를 두 줄 넓혀서 이음새를 겹치고, 부스러기는 뺀다
vq = np.zeros(len(v), bool)
for _ in range(2): vq[:] = False; vq[f[x]] = True; x = q & (x | vq[f].any(1))
F = f[x]; lab = cc(sp.coo_matrix((np.ones(3 * len(F)), (np.r_[F[:, 0], F[:, 1], F[:, 2]], np.r_[F[:, 1], F[:, 2], F[:, 0]])), (len(v), len(v))), directed=False)[1]; cn = np.bincount(lab[F[:, 0]], minlength=lab.max() + 1); k = cn[lab[F[:, 0]]] > 400; F = F[k]; print('덩어리', (cn > 400).sum(), '큰 것', np.sort(cn)[::-1][:8], '면', len(F))
u, iv = np.unique(F, return_inverse=True); F = iv.reshape(-1, 3); V = v[u]; np.savez('work/lite/inside.npz', v=V, f=F, c=c[u])
import collections
for z in range(-520, -1201, -60): m = np.abs(V[:, 2] - z) < 15; print(z, m.sum(), V[m].min(0).round(0)[:2] if m.any() else '', V[m].max(0).round(0)[:2] if m.any() else '', np.median(c[u][m], 0).round(2) if m.any() else '')
