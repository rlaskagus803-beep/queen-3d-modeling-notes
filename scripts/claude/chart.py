"""줄인 모형을 그림 칸으로 나눈다. 이어진 면을 방향이 비슷한 것끼리 묶어 펴고, 펴면서 서로 겹치는 면은 따로 떼어 겹침을 없앤다."""
import numpy as np; from collections import deque
def charts(v, f, cs=.5, res=.6):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); ar = np.linalg.norm(n, axis=1); n = np.where(ar[:, None] > 1e-6, n / np.maximum(ar, 1e-12)[:, None], [0, -1., 0]); E = {}
    for i, t in enumerate(f):
        for a, b in ((0, 1), (1, 2), (2, 0)): E.setdefault((min(t[a], t[b]), max(t[a], t[b])), []).append(i)
    nb = [[] for _ in f]; [(nb[q[i]].append(q[j])) for q in E.values() if len(q) == 2 for i, j in ((0, 1), (1, 0))]; ch = np.full(len(f), -1); uv = np.zeros((len(f), 3, 2)); c = 0; order = np.argsort(-ar); off = 0.
    fs = [set(map(int, t)) for t in f]
    for s in order:
        if ch[s] >= 0: continue
        N_ = n[s].copy(); acc = n[s] * ar[s]; mem = []
        for rnd in range(2):  # 한 번 자라 본 뒤 평균 방향으로 다시 자란다
            u = np.cross(N_, [0, 0, 1.] if abs(N_[2]) < .9 else [1., 0, 0]); u /= np.linalg.norm(u); w = np.cross(N_, u); own = {}; mem = []; seen = {int(s)}; Q = deque([int(s)]); acc = np.zeros(3)
            while Q:
                i = Q.popleft()
                if n[i] @ N_ < cs and i != s: continue
                p = np.c_[v[f[i]] @ u, v[f[i]] @ w] / res; lo, hi = np.floor(p.min(0)).astype(int), np.ceil(p.max(0)).astype(int); e1, e2 = p[1] - p[0], p[2] - p[0]; d = e1[0] * e2[1] - e1[1] * e2[0]; cells = []
                if abs(d) > 1e-9 and (hi - lo).prod() < 200000:
                    x, y = np.meshgrid(np.arange(lo[0], hi[0]) + .5, np.arange(lo[1], hi[1]) + .5); w1 = ((x - p[0, 0]) * e2[1] - (y - p[0, 1]) * e2[0]) / d; w2 = (e1[0] * (y - p[0, 1]) - e1[1] * (x - p[0, 0])) / d; m = (w1 > 0) & (w2 > 0) & (w1 + w2 < 1); cells += list(zip(np.floor(x[m]).astype(int).tolist(), np.floor(y[m]).astype(int).tolist()))
                if not cells: cells = [tuple(np.floor(p.mean(0)).astype(int).tolist())]; t = 2
                else: t = max(2, .08 * len(cells))
                if sum((o := own.get(q)) is not None and not (fs[o] & fs[i]) for q in cells) >= t: continue  # 이미 다른 면이 앉은 자리
                for q in cells: own.setdefault(q, i)
                mem.append(i); acc += n[i] * ar[i]
                for j in nb[i]:
                    if j not in seen and ch[j] < 0: seen.add(j); Q.append(j)
            if rnd == 0:
                a = acc / max(np.linalg.norm(acc), 1e-12)
                if n[s] @ a < cs + .1: break
                N_ = a
        for i in mem: ch[i] = c; uv[i] = np.c_[v[f[i]] @ u, v[f[i]] @ w]
        q = uv[mem].reshape(-1, 2); uv[mem] += [off - q[:, 0].min(), -q[:, 1].min()]; off += np.ptp(q[:, 0]) + 5; c += 1
    return ch, uv
