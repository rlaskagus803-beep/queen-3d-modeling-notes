"""파츠 하나: 뽑은 GLB의 잔굴곡을 펴고, 얇은 천의 겉과 안을 벌리고, 면을 줄일 때 쓸 무게를 정한다. 안쪽과 아래쪽 면은 지우지 않는다.
인자: 입력.glb 이름 [펴는횟수] [천두께]   결과: work/f/이름_dense.npz (1 = 1/1000)"""
import sys, time, numpy as np; sys.path.insert(0, 'scripts'); sys.dont_write_bytecode = True; import glb; from scipy.spatial import cKDTree; from scipy.sparse.csgraph import connected_components as cc; import scipy.sparse as sp
if sys.argv[1].endswith('.npz'):
    q = np.load(sys.argv[1]); v, f = q['v'] / 1000., q['f']; d, j = cKDTree(q['v_']).query(q['v'], k=4, workers=8); w = 1 / (d + .5); c = (q['c_'][j] * w[..., None]).sum(1) / w.sum(1)[:, None]
else: v, f, c, _ = glb.load(sys.argv[1])
nm = sys.argv[2]; IT = int(sys.argv[3]) if len(sys.argv) > 3 else 6; TH = float(sys.argv[4]) if len(sys.argv) > 4 else 0; v = v * 1000.; c = c[:, :3].astype('f8'); t0 = time.time()
def nor(v, f): q = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); o = np.stack([sum(np.bincount(f[:, i], q[:, k], len(v)) for i in range(3)) for k in range(3)], 1); return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
lab = cc(sp.coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), directed=False)[1]; ct = np.bincount(lab[f[:, 0]]); k = ct[lab[f[:, 0]]] > max(400, .002 * len(f)); print(nm, '덩어리', sorted(ct[ct > 50].tolist(), reverse=True)[:12], '버린 면', (~k).sum(), '/', len(f)); f = f[k]; us, iv = np.unique(f, return_inverse=True); f = iv.reshape(-1, 3); v, c = v[us], c[us]; n = len(v)
E = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; A = sp.coo_matrix((np.ones(2 * len(E), 'f4'), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); A.data[:] = 1; A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; v0 = v.copy()
for i in range(IT): v = v + .5 * (A @ v - v); v = v - .52 * (A @ v - v)
if 'dark' in sys.argv:  # 검은 천 쪽만 밋밋하게 편다(반바지 레깅스)
    m = (c.mean(1) < .05).astype('f8'); m = np.minimum(m, A @ m)
    for _ in range(25): m = .5 * m + .5 * (A @ m)
    x = v.copy()
    for i in range(260): x = x + .6 * (A @ x - x); x = x - .605 * (A @ x - x) if i % 1 == 0 else x
    v = v + (x - v) * np.clip((m - .5) * 3, 0, 1)[:, None]
nr = nor(v, f); print('민 거리', np.linalg.norm(v - v0, axis=1).mean().round(2))
if TH:
    q = nr.copy()
    for _ in range(4): q = .5 * q + .5 * (A @ q)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9); T = cKDTree(np.c_[v, q * 8]); d, j = T.query(np.c_[v, -q * 8], distance_upper_bound=TH + 4, workers=8); ok = np.isfinite(d); j = np.where(ok, j, 0); t = ((v - v[j]) * q).sum(1); g = np.where(ok, np.clip((TH - t) / 2, 0, TH / 2 + 2), 0); print('두께 가운데값', np.median(t[ok]).round(1), '얇은 점', ok.mean().round(2))
    for _ in range(6): g = np.maximum(.5 * g + .5 * (A @ g), .9 * g)
    for _ in range(12): g = .5 * g + .5 * (A @ g)
    for _ in range(6): q = .5 * q + .5 * (A @ q)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9); v = v + q * g[:, None]; nr = nor(v, f); print('벌린 양', g[g > .3].mean().round(2), (g > .3).mean().round(2))
if {'cull', 'cullb', 'cullt', 'cullx'} & set(sys.argv):  # 막힌 몸통 속에 겹겹이 든 면만 뺀다. 80방향 어디서든 보이는 면과 그 둘레는 남긴다(아래와 위에서 보는 것도 넣음)
    n80 = 80; i = np.arange(n80) + .5; ph = np.arccos(1 - 2 * i / n80); th = np.pi * (1 + 5 ** .5) * i; DR = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1); DR = DR[DR[:, 2] > -.15] if 'cullb' in sys.argv else DR[DR[:, 2] < .3] if 'cullt' in sys.argv else DR[DR[:, 0] > .06] if 'cullx' in sys.argv else DR  # cullb: 밑이 다른 파츠로 막히는 것은 밑에서 들여다본 것을 빼고 센다
    S = np.concatenate([v, v[f].mean(1)]).astype('f4'); mx = np.abs(S).max() * 1.75; g_ = 3.2; see = np.zeros(n, bool)
    for d in DR.astype('f4'): r = np.cross(d, [0, 0, 1.]) if abs(d[2]) < .95 else np.cross(d, [1., 0, 0]); r = (r / np.linalg.norm(r)).astype('f4'); u = np.cross(d, r); G = int(2 * mx / g_) + 2; a, b = ((S @ r + mx) / g_).astype(int), ((S @ u + mx) / g_).astype(int); z = S @ d; Z = np.full((G, G), -9e9, 'f4'); np.maximum.at(Z, (a, b), z); see |= (z[:n] > Z[a[:n], b[:n]] - 2.6) & (nr @ d > .05)
    q = see.astype('f4')
    for _ in range(8): q = np.maximum(q, (A @ q > .01).astype('f4'))
    for _ in range(6): q = np.minimum(q, (A @ q > .999).astype('f4'))
    k = q[f].min(1) > 0; l2 = cc(sp.coo_matrix((np.ones(k.sum() * 2), (np.r_[f[k, 0], f[k, 1]], np.r_[f[k, 1], f[k, 2]])), (n, n)), directed=False)[1]; ct = np.bincount(l2[f[k, 0]], minlength=n); k[np.where(k)[0][ct[l2[f[k, 0]]] < 500]] = False; print('안 보이는 속 면 뺌', (~k).sum(), '/', len(f)); f = f[k]; us, iv = np.unique(f, return_inverse=True); f = iv.reshape(-1, 3); v, v0, c, nr = v[us], v0[us], c[us], nr[us]; A = A[us][:, us]; A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A
o = nr.copy()
for _ in range(7): o = A @ o
L = np.linalg.norm(o, axis=1); w = np.clip(.2 + .72 * np.clip((1 - L / np.quantile(L, .9)) / .22, 0, 1), .05, .94); np.savez(f'work/f/{nm}_dense.npz', v=v.astype('f4'), v0=v0.astype('f4'), f=f.astype('i4'), c=c.astype('f4'), n=nr.astype('f4'), w=w.astype('f4')); print('끝', nm, len(f), round(time.time() - t0, 1))
