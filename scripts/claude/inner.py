"""얇은 껍질에서 안쪽 면이 바깥으로 비어져 나온 곳을 지운다. 면의 앞쪽 가까이에 마주 보는 면이 있고 뒤쪽은 텅 비어 있으면 뒤집혀 튀어나온 안쪽 면이다. 입력과 출력: work/p/queen.pkl"""
import pickle, numpy as np
from mathutils import Vector; from mathutils.bvhtree import BVHTree
F = 'D:/ai-tools/queen-local3d-1229/work/p/queen.pkl'; P = pickle.load(open(F, 'rb'))
for k in ('Torso', 'Body', 'hairA', 'hairB'):
    p = P[k]; v, f = p['v'], np.asarray(p['f']); t = BVHTree.FromPolygons(v.tolist(), f.tolist()); c = v[f].mean(1); n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); d = np.zeros(len(f), bool)
    for i in range(len(f)):
        a, b = Vector(c[i]), Vector(n[i]); q = t.ray_cast(a + b * .02, b, 4.)
        if q[0] is None or q[1].dot(b) > -.2: continue
        d[i] = t.ray_cast(a - b * .02, -b, 2000.)[0] is None and t.ray_cast(q[0] + b * .02, b, 2000.)[0] is not None  # 얇은 것(장갑, 끈)이 통째로 뒤집힌 경우는 남긴다
    if k == 'Torso':  # 겉면에 붙어 있는 안쪽 면은 안으로 조금 밀어 넣는다
        w = np.zeros(len(v)); mv = np.zeros_like(v)
        for i in np.where(~d)[0]:
            a, b = Vector(c[i]), Vector(n[i]); q = t.ray_cast(a - b * .02, -b, 3.)
            if q[0] is None or q[1].dot(b) > -.5: continue
            q2 = t.ray_cast(a + b * .02, b, 12.)
            if q2[0] is None: w[f[i]] += 1; mv[f[i]] += n[i]
        g = w > 0; mv[g] /= np.maximum(np.linalg.norm(mv[g], axis=1, keepdims=True), 1e-9); p['v'] = v + mv * 2.2; print(k, '안으로 민 꼭짓점', int(g.sum()))
    p['f'] = f[~d]
    if 'uv' in p: p['uv'] = np.asarray(p['uv'])[~d]
    print(k, '지운 안쪽 면', int(d.sum()), '/', len(f))
# 코트 앞자락과 옆자락 사이로 다리가 비치는 틈을 뒤에서 막는다
t = BVHTree.FromPolygons(P['Body']['v'].tolist(), np.asarray(P['Body']['f']).tolist()); V, G = [], []; ys = np.arange(-100, 21, 1.)
for sd in (1, -1):
    pr = None
    for z in np.arange(-704, -1001, -4.):
        h = np.array([(lambda q: q[0].x * sd if q[0] is not None else -999.)(t.ray_cast(Vector((sd * 500, y, z)), Vector((-sd, 0, 0)))) for y in ys]); up = np.array([min(h[max(0, i - 14):i + 1].max(), h[i:i + 15].max()) for i in range(len(h))]); g = np.where((h < up - 30) & (up > 90))[0]
        if not len(g): continue
        g = g[(g > 5) & (g < len(h) - 6)]
        if not len(g): continue
        a, b = g.min() - 2, g.max() + 2
        if b - a > 34 or abs(h[a] - h[b]) > 48: continue
        i = len(V); V += [(sd * (h[a] - 1.5), ys[a] - 2, z), (sd * (h[b] - 1.5), ys[b] + 2, z)]
        if pr is not None and pr[1] - z < 30: G += [(pr[0], pr[0] + 1, i + 1), (pr[0], i + 1, i)]
        pr = (i, z)
if V: P['Slit'] = dict(v=np.array(V, float), f=np.array(G), c=np.tile(np.array([[.15, .1, .11]]) ** 2.2, (len(V), 1))); print('안으로 막은 틈 면(지운 것 아님)', len(G))
pickle.dump(P, open(F, 'wb'))
