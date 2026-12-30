"""0단계: 겹벽 머리통에서 바깥벽만 남긴다. work/headM_outer.npz"""
import sys; sys.path.insert(0, 'scripts')
from facelib import *
import scipy.sparse as SP
from scipy.sparse.csgraph import connected_components as CCo
v, f, c, J = glb.load('work/pixalmv_headM_42s.glb'); k = np.load('work/_o_out.npz')['keep'].astype(float); n = len(v); E = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; M = SP.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr(); M = ((M + M.T) > 0).astype('f8'); M = SP.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M
for i in range(12): k = .5 * k + .5 * (M @ k)
K_ = k > .5; F = f[K_[f].all(1)]; e = np.r_[F[:, [0, 1]], F[:, [1, 2]]]; _, l = CCo(SP.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False); g = np.bincount(l).argmax(); F = F[l[F[:, 0]] == g]
ed = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); _, ct = np.unique(ed[:, 0] * n + ed[:, 1], return_counts=True); use = np.unique(F); mp = -np.ones(n, 'i8'); mp[use] = np.arange(len(use)); np.savez('work/headM_outer.npz', v=v[use], f=mp[F]); print('바깥벽', len(use), len(F), '열린 모서리', (ct == 1).sum())
