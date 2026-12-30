"""2단계: 안쪽 겹벽을 버리고 살 그림(clean.png)을 색으로 입힌다. 결과 work/face2.npz: V(그림 자리용), Vz(원화 비율로 줄인 모양), F, C(선형 색), T(구멍 표시)"""
import sys; sys.path.insert(0, 'scripts')
from facelib import *
import scipy.sparse as SP
from scipy.sparse.csgraph import connected_components as CCo
from scipy.spatial import cKDTree
from scipy import ndimage as N
q = np.load('work/face1.npz'); V, F, T = q['V'], q['F'], q['T']
E = np.r_[F[:, [0, 1]], F[:, [1, 2]]]; k, l = CCo(SP.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V),) * 2), directed=False); cnt = np.bincount(l); print('덩어리', np.sort(cnt)[::-1][:8], '구멍 점이 든 덩어리', {int(a): int((l[T == a] == np.bincount(l[T == a]).argmax()).sum()) for a in (1, 2, 3)}, [int(cnt[np.bincount(l[T == a]).argmax()]) for a in (1, 2, 3)])
g = np.bincount(l[T > 0]).argmax(); fk = l[F[:, 0]] == g; F = F[fk]; use = np.unique(F); mp = -np.ones(len(V), 'i8'); mp[use] = np.arange(len(use)); V, F, T = V[use], mp[F], T[use]
def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); o = np.zeros_like(v)
    for i in range(3): np.add.at(o, f[:, i], n)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
n = normals(V, F)
if (n * V).sum(1).mean() < 0: F = F[:, ::-1]; n = -n
print('바깥벽만', len(V), len(F))
A = np.asarray(Image.open('part/head/clean.png').convert('RGB')).astype('f8') / 255; A = np.where(A <= .04045, A / 12.92, ((A + .055) / 1.055) ** 2.4)
raw = np.asarray(Image.open('part/head/out_front.png').convert('RGB')).astype('f4'); bg = np.median(raw[:8].reshape(-1, 3), 0); M = N.binary_fill_holes(N.binary_opening(np.abs(raw - bg).max(2) > 22, iterations=2)); M = N.binary_erosion(M, iterations=6); k = N.distance_transform_edt(~M, return_distances=False, return_indices=True); A = A[k[0], k[1]]
cam = np.array([0, -D, 0.]); d = V - cam; r = np.linalg.norm(d, axis=1); face = -(n * d).sum(1) / r; p = v2d(V); G = 512; a, b = (p[:, 1] * G / 1254).astype(int).clip(0, G - 1), (p[:, 0] * G / 1254).astype(int).clip(0, G - 1); zb = np.full((G, G), 9e9); np.minimum.at(zb, (a, b), r); zb = N.minimum_filter(zb, 7); s = np.clip((face - .22) / .55, 0, 1) * (r < zb[a, b] + .022); s = s * s * (3 - 2 * s)
s = np.where((p[:, 1] > 935) & (V[:, 1] < -.17), 0, s)
s = np.where((V[:, 2] < ray((625, 958), np.array(-.2))[2] + .01) & (V[:, 1] < -.10), 0, s) if False else s
t = np.stack([N.map_coordinates(A[..., i], [p[:, 1], p[:, 0]], order=1, mode='nearest') for i in range(3)], 1)
# 안 보이는 살: 옆그림을 쓰지 않고 앞에서 본 살색(볼 가장자리)을 부드럽게 퍼뜨린다
gd = s > .9; rng = np.random.default_rng(1); sk = np.where(gd & (t.min(1) > .35))[0]; sk = rng.choice(sk, 3000, False); X, Y = V[sk], t[sk]; ok_ = (Y[:, 1] / Y[:, 0] > .52); X, Y = X[ok_], Y[ok_]; edge = gd & (face < .75) & (t.min(1) > .4); tone = np.median(t[edge], 0); print('가장자리 살색', (tone ** (1 / 2.2) * 255).round())
base = np.zeros_like(t)
for z in range(0, len(V), 20000):
    e = slice(z, z + 20000); d2 = ((V[e] ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * V[e] @ X.T).clip(0); w = np.exp(-d2 / (2 * .05 ** 2)); base[e] = (w @ Y + 6 * tone) / (w.sum(1, keepdims=True) + 6)
C = base * (1 - s[:, None]) + t * s[:, None]
E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; Mx = SP.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V),) * 2).tocsr(); Mx = ((Mx + Mx.T) > 0).astype('f8'); Mx = SP.diags(1 / np.maximum(np.asarray(Mx.sum(1)).ravel(), 1)) @ Mx
zz = ray((625, 958), np.array(-.2))[2]; w1 = np.clip(1 - np.abs(V[:, 2] - zz + .012) / .035, 0, 1) * (V[:, 1] < -.02) * (np.abs(V[:, 0]) < .17); w1 = np.clip(w1 * 2, 0, 1); ear = np.clip(1 - np.abs(np.abs(p[:, 0] - 625) - 340) / 60, 0, 1) * (p[:, 1] > 510) * (p[:, 1] < 790); w1 = np.maximum(w1, np.clip(ear * 2, 0, 1) * .6)[:, None]
for i in range(150): C += (Mx @ C - C) * .7 * (w1 if i > 25 else np.minimum(w1, 1))
np.savez('work/face2.npz', V=V, Vz=zmap(V), F=F, C=C, T=T, N=n)
