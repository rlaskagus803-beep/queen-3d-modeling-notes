"""v3 2단계: 옮긴 모형을 이어 붙인다. 허리와 팔에서 상체와 몸을 자르고, 회색 머리통을 빼고, 각진 곳을 편다. 결과: work/v3/mid.pkl"""
import json, sys, pickle, time, numpy as np, scipy.sparse as sp; sys.path.insert(0, 'scripts'); sys.dont_write_bytecode = True
from scipy.sparse.csgraph import connected_components as cc
from scipy.spatial import cKDTree
C = json.load(open('scripts/v3.json')); t0 = time.time(); ss = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1)); ld = lambda n: (lambda q: (q['v'].astype(float), q['f'], q['c'].astype(float)))(np.load(f'work/v3/w_{n}.npz')); OUT = {}
def adj(f, n): E = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; A = sp.coo_matrix((np.ones(2 * len(E), 'f4'), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); A.data[:] = 1; return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
def taubin(v, f, w, it, lam=.6, mu=-.62):
    A = adj(f, len(v)); w = np.asarray(w, float); [w := .5 * w + .5 * (A @ w) for _ in range(8)]; w = w[:, None]
    for _ in range(it): v = v + lam * w * (A @ v - v); v = v + mu * w * (A @ v - v)
    return v
def pick(v, f, c, k): f = f[k]; u, iv = np.unique(f, return_inverse=True); return v[u], iv.reshape(-1, 3), c[u]
def comps(v, f): return cc(sp.coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), directed=False)[1]
def big(v, f, c, mn): L = comps(v, f); n = np.bincount(L[f[:, 0]], minlength=L.max() + 1); return pick(v, f, c, n[L[f[:, 0]]] >= mn)
def cut(v, f, c, ax, h, keep_above, reg):
    """reg인 면만 v[ax]=h 평면에서 반듯하게 자른다"""
    sg = 1 if keep_above else -1; d = (v[:, ax] - h) * sg; q = d[f] >= 0; n = q.sum(1); keep = ~reg | (n == 3); t = np.where(reg & (n > 0) & (n < 3))[0]; o = np.array([[i for i in range(3) if q[a, i] == (n[a] == 1)][0] for a in t], int).reshape(-1); P0, P1, P2 = [f[t, (o + i) % 3] for i in range(3)]
    def mid(a, b): lo, hi = np.minimum(a, b), np.maximum(a, b); s = (d[lo] / (d[lo] - d[hi]))[:, None]; return lo * len(v) + hi, v[lo] + (v[hi] - v[lo]) * s, c[lo] + (c[hi] - c[lo]) * s
    k1, x1, c1 = mid(P0, P1); k2, x2, c2 = mid(P0, P2); K, ix, iv = np.unique(np.r_[k1, k2], return_index=True, return_inverse=True); i1, i2 = len(v) + iv[:len(t)], len(v) + iv[len(t):]; V, Cc = np.r_[v, np.r_[x1, x2][ix]], np.r_[c, np.r_[c1, c2][ix]]; one = n[t] == 1
    F = np.r_[f[keep], np.c_[P0, i1, i2][one], np.c_[i1, P1, P2][~one], np.c_[i1, P2, i2][~one]]; return pick(V, F, Cc, np.ones(len(F), bool))
# 상체
v, f, c = ld('torso'); g = np.clip(c, 0, 1) ** (1 / 2.2); cx = -9; zw, za = C['cut_waist'], C['cut_arm']
x = np.abs(v[f][:, :, 0] - cx); v, f, c = cut(v, f, c, 2, zw - 4, True, x.max(1) < 100); x = np.abs(v[f][:, :, 0] - cx); v, f, c = cut(v, f, c, 2, za - 4, True, x.min(1) > 120); v, f, c = big(v, f, c, 300); OUT['Torso'] = dict(v=v, f=f, c=c)
# 몸
v, f, c = ld('body7'); x = np.abs(v[f][:, :, 0]).mean(1); v, f, c = cut(v, f, c, 2, zw + 2, False, x < 100); x = np.abs(v[f][:, :, 0]).mean(1); v, f, c = cut(v, f, c, 2, za + 2, False, x >= 100); Lb = comps(v, f); n = np.bincount(Lb[f[:, 0]], minlength=Lb.max() + 1); drop = np.zeros(Lb.max() + 1, bool)
for l in np.where(n > 0)[0]:
    q = v[Lb == l]
    if n[l] > 200: print('  몸 덩어리', n[l], q.min(0).round(), q.max(0).round())
    if q[:, 2].max() > min(zw, za) - 30 and n[l] < 20000 and 55 < abs(q[:, 0].mean() - cx) < 125 or n[l] < 300: drop[l] = True
v, f, c = pick(v, f, c, ~drop[Lb[f[:, 0]]]); OUT['Body'] = dict(v=v, f=f, c=c)
# 머리카락: 회색 머리통 빼기
for n_ in ('hairA', 'hairB'):
    v, f, c = ld(n_); g = np.clip(c, 0, 1) ** (1 / 2.2); q = ((g[:, 0] - g[:, 2]) > .1).astype(float); A = adj(f, len(v)); [q := .5 * q + .5 * (A @ q) for _ in range(10)]; k = (q > .5)[f].all(1)
    if n_ == 'hairA': z = v[f]; k &= ~((z[:, :, 2].min(1) < C['cut_curl']) & (np.abs(z[:, :, 0]).min(1) > 22))
    v, f, c = big(*pick(v, f, c, k), 3000); OUT[n_] = dict(v=v, f=f, c=c)
v, f, c = ld('bun'); OUT['Bun_L'] = dict(v=v, f=f, c=c)
for k, p in OUT.items(): print(k, len(p['f']), p['v'].min(0).round(), p['v'].max(0).round())
pickle.dump(OUT, open('work/v3/mid.pkl', 'wb')); print(round(time.time() - t0, 1))
