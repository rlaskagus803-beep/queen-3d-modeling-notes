"""부품마다 원화 좌표(가로 x-422.6, 깊이 y, 높이 -원화y, 단위는 원화 1픽셀)로 옮기는 값을 찾는다. work/p/asm.json: 이름 -> [배율 xyz, 이동 xyz]"""
import sys, json, pickle, numpy as np; sys.path.insert(0, 'scripts'); import glb
from scipy.spatial import cKDTree
A = {}; FP = pickle.load(open('work/face3.pkl', 'rb')); H = FP['Head']['v']; eye = (FP['Iris_L']['v'].mean(0) + FP['Iris_R']['v'].mean(0)) / 2
kh = 65 / .3065; A['head'] = [[kh] * 3, [-eye[0] * kh, 0, -147.6 - eye[2] * kh]]; print('머리 배율', kh)
ap = lambda n, v: v * A[n][0] + A[n][1]; Ha = ap('head', H); hn = None
def cam(n): return json.load(open(f'work/p/{n}_cam.json'))['f']
BOX = dict(body7=((107, 314, 921, 1465), .809), torso=((21, 29, 1239, 888), .764), hairA=((222, 70, 782, 871), 1.162), hairB=((19, 36, 998, 935), .951))
def front(n):  # 입력 앞그림을 거쳐 원화 자리로
    d, k, x0, y0 = cam(n); (a, b, c, e), s = BOX[n]; cx, cy = (a + c) / 2, (b + e) / 2; k2, ox, oy = k / s, x0 / s + cx, y0 / s + cy
    if n == 'torso': k2, ox, oy = k2 / 2.508, ox / 2.508 + 262, oy / 2.508 + 300
    if n in ('torso', 'body7'): q = 1400 / 1216; k2, ox, oy = k2 / q, (ox - 37) / q, (oy - 68) / q; ox -= 422.6
    else: q = 1024 / (320 if n == 'hairA' else 570); k2, ox, oy = k2 / q, (ox - 512) / q, oy / q + 20
    return k2, ox, oy
for n in BOX: k, ox, oy = front(n); A[n] = [[k] * 3, [ox, 0, -oy]]; print(n, '배율', round(k, 1), '자리', round(ox, 1), round(oy, 1))
def icp(src, dst, s, t, it=40, trim=.7, aniso=True):
    s, t = np.array(s, float), np.array(t, float); kd = cKDTree(dst)
    for i in range(it):
        p = src * s + t; d, j = kd.query(p, workers=3); o = d < np.quantile(d, trim); a, b = src[o], dst[j[o]]
        if aniso:
            for q in range(3): M = np.c_[a[:, q], np.ones(len(a))]; r = np.linalg.lstsq(M, b[:, q], rcond=None)[0]; s[q], t[q] = s[q] * .3 + r[0] * .7, t[q] * .3 + r[1] * .7
        else: am, bm = a.mean(0), b.mean(0); u = ((a - am) * (b - bm)).sum() / ((a - am) ** 2).sum(); s[:] = u; t = bm - am * u
    p = src * s + t; d = kd.query(p, workers=3)[0]; return s.tolist(), t.tolist(), np.quantile(d, [.25, .5, .7])
for n in ('hairA', 'hairB'):  # 머리카락에 붙어 나온 회색 머리통을 진짜 머리에 겹친다
    v, f, c, _ = glb.load(f'work/pixalmv_{n}_42_1536.glb'); g = np.clip(c[:, :3], 0, 1) ** (1 / 2.2); q = (g[:, 0] - g[:, 2] < .06) & (g.max(1) < .75); gv = v[q].astype(float); gv = gv[np.random.default_rng(0).choice(len(gv), min(len(gv), 25000), False)]; s, t = A[n]; k = s[0]
    t = [t[0], np.quantile(Ha[:, 1], .001) - np.quantile(gv[:, 1], .001) * k, t[2]]; r = icp(gv, Ha, s, t, 50, .75); A[n] = [r[0], r[1]]; print(n, '회색', q.sum(), '배율', np.round(r[0], 1), '이동', np.round(r[1], 1), '남은 거리(원화 px)', r[2].round(2))
T = np.load('work/p/torso_dense.npz')['v']; B = np.load('work/p/body7_dense.npz')['v']; Ba, Ta = ap('body7', B), ap('torso', T)
print('상체 범위', Ta.min(0).round(1), Ta.max(0).round(1), '몸 범위', Ba.min(0).round(1), Ba.max(0).round(1)); bot = Ta[:, 2].min()
w = lambda V, z, x=70: V[(np.abs(V[:, 2] - z) < 3) & (np.abs(V[:, 0]) < x)]
for z in (bot + 8, bot + 25, bot + 45): a, b = w(Ta, z), w(Ba, z); print('허리 높이', round(z), '상체 x', a[:, 0].min().round(1), a[:, 0].max().round(1), 'y', a[:, 1].min().round(1), a[:, 1].max().round(1), '| 몸 x', b[:, 0].min().round(1), b[:, 0].max().round(1), 'y', b[:, 1].min().round(1), b[:, 1].max().round(1))
hn = Ha[(Ha[:, 2] < Ha[:, 2].min() + 12)]; tn = Ta[Ta[:, 2] > Ta[:, 2].max() - 4]; print('목 아래 끝', hn.min(0).round(1), hn.max(0).round(1), '목깃 위', tn.min(0).round(1), tn.max(0).round(1))
json.dump(A, open('work/p/asm.json', 'w'), indent=1)
