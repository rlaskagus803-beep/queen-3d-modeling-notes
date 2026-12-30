"""면 줄이기 준비: 점마다 밖에서 얼마나 잘 보이는지(0-1) 잰다. 여러 방향에서 깊이를 재서 가려진 점을 찾는다."""
import pickle, numpy as np, scipy.ndimage as N, time
t = time.time(); P = pickle.load(open('work/p/queen2.pkl', 'rb')); K = list(P); X = np.vstack([P[k]['v'] for k in K]); of = np.cumsum([0] + [len(P[k]['v']) for k in K]); S = np.vstack([X] + [P[k]['v'][np.asarray(P[k]['f'])].mean(1) for k in K]); vis = np.zeros(len(X)); n = 0
for el in (-25, 0, 25, 60):
    for az in range(0, 360, 30 if el != 60 else 90):
        a, e = np.radians(az), np.radians(el); d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); r = np.array([np.cos(a), np.sin(a), 0]); u = np.cross(r, -d) * -1; px = lambda q: ((q @ r + 700).astype(int), (q @ u + 1600).astype(int)); D = np.full((1400, 3000), -9e9, 'f4'); i, j = px(S); np.maximum.at(D, (i, j), (S @ d).astype('f4')); D = N.grey_closing(D, 3); i, j = px(X); vis += (X @ d) > D[i, j] - 3.5; n += 1
vis /= n; np.savez('work/lite/vis.npz', **{k: vis[of[m]:of[m + 1]].astype('f4') for m, k in enumerate(K)}); print(n, round(time.time() - t, 1), {k: round(float(vis[of[m]:of[m + 1]].mean()), 2) for m, k in enumerate(K) if k[:4] != 'Face'})
