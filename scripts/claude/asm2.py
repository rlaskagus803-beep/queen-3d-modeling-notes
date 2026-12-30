"""부품을 원화 좌표에서 조립한다. work/p/queen.pkl: 이름 -> v,f,uv(면 모서리마다),img 또는 c(점 색), keys"""
import json, pickle, sys, numpy as np; sys.path.insert(0, 'scripts')
from scipy.spatial import cKDTree
import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components as cc
A = json.load(open('work/p/asm.json')); PR = json.load(open('scripts/asm_par.json')); ap = lambda n, v: v * np.array(A[n][0]) + np.array(A[n][1]); ss = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1)); OUT = {}
def low(n): q = np.load(f'work/p/{n}.npz'); return q['v'].astype(float), q['f'], q['uv']
def comp(v, f): n = len(v); return cc(sp.coo_matrix((np.ones(3 * len(f)), (np.r_[f[:, 0], f[:, 1], f[:, 2]], np.r_[f[:, 1], f[:, 2], f[:, 0]])), (n, n)), directed=False)[1]
def pick(v, f, uv, keep): f2, uv2 = f[keep], uv[keep]; u = np.unique(f2); m = -np.ones(len(v), int); m[u] = np.arange(len(u)); return v[u], m[f2], uv2, u
def clip(v, f, uv, zc, above, reg):
    """reg인 면만 높이 zc에서 반듯하게 자른다. above면 위쪽을 남긴다"""
    sg = 1 if above else -1; d = (v[:, 2] - zc) * sg; q = d[f] >= 0; c = q.sum(1); keep = ~reg | (c == 3); F, UVs, V = [f[keep]], [uv[keep]], [v]; N0 = len(v); mem = {}; nv = []
    for t in np.where(reg & (c > 0) & (c < 3))[0]:
        i0 = [i for i in range(3) if q[t, i] == (c[t] == 1)][0]; r = [i0, (i0 + 1) % 3, (i0 + 2) % 3]; P_ = [int(f[t, i]) for i in r]; T_ = [uv[t, i] for i in r]; ids, us = [], []
        for j in (1, 2):
            a, b = P_[0], P_[j]; s = d[a] / (d[a] - d[b]); k = (min(a, b), max(a, b))
            if k not in mem: mem[k] = N0 + len(nv); nv.append(v[a] + (v[b] - v[a]) * s)
            ids.append(mem[k]); us.append(T_[0] + (T_[j] - T_[0]) * s)
        if c[t] == 1: F.append([[P_[0], ids[0], ids[1]]]); UVs.append([[T_[0], us[0], us[1]]])
        else: F.append([[ids[0], P_[1], P_[2]], [ids[0], P_[2], ids[1]]]); UVs.append([[us[0], T_[1], T_[2]], [us[0], T_[2], us[1]]])
    v = np.r_[v, np.array(nv).reshape(-1, 3)]; f = np.concatenate([np.asarray(x) for x in F]).astype(int); uv = np.concatenate([np.asarray(x, float) for x in UVs]); return pick(v, f, uv, np.ones(len(f), bool))[:3]
ROT = dict(f=lambda x: x, l=lambda x: np.c_[x[:, 1], -x[:, 0], x[:, 2]], b=lambda x: np.c_[-x[:, 0], -x[:, 1], x[:, 2]], r=lambda x: np.c_[-x[:, 1], x[:, 0], x[:, 2]])
def unwarp(n, v, f, it=12):
    """색을 입힐 때 그림 쪽으로 당긴 만큼 겉면 자체를 옮긴다. 그러면 무늬와 윤곽이 그림 자리에 온다"""
    from scipy import ndimage as N
    from camfit import project
    FL = np.load(f'work/p/{n}_flow2.npz'); cam = json.load(open(f'work/p/{n}_cam.json')); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); vn = np.zeros_like(v)
    for i in range(3): np.add.at(vn, f[:, i], fn)
    E = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; dg = np.maximum(np.bincount(E.ravel(), minlength=len(v)), 1)[:, None]
    def av(x): o = np.zeros_like(x); np.add.at(o, E[:, 0], x[E[:, 1]]); np.add.at(o, E[:, 1], x[E[:, 0]]); return o / dg
    for _ in range(4): vn = vn * .5 + av(vn) * .5
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12); D, W = np.zeros_like(v), np.full((len(v), 1), 1e-3)
    for k in 'fb':
        if k not in FL: continue
        d, kk, _, _ = cam[k]; X = ROT[k](v); u, w = project(X, cam[k], 20.); q = [w / 2, u / 2]; du, dw = [N.map_coordinates(FL[k][i], q, order=1, mode='nearest') for i in (1, 0)]; s = kk * d / (d + X[:, 1]); wt = np.clip(-(ROT[k](vn))[:, 1] + .15, 0, 1)[:, None]; D += np.c_[du / s * (1 if k == 'f' else -1), du * 0, -dw / s] * wt; W += wt
    D /= W
    for _ in range(it): D = D * .4 + av(D) * .6
    return v + D
def slic(v, f, z, sel):
    """높이 z의 단면에서 고른 쪽의 가장 큰 고리"""
    d = v[:, 2] - z; q = d[f] > 0; g = f[(q.sum(1) == 1) | (q.sum(1) == 2)]; S_ = []
    for i in range(3):
        a, b = g[:, i], g[:, (i + 1) % 3]; h = (d[a] > 0) != (d[b] > 0); s = np.where(h, d[a] / np.where(h, d[a] - d[b], 1), 0)[:, None]; S_.append(np.where(h[:, None], v[a] + (v[b] - v[a]) * s, np.nan))
    S_ = np.stack(S_, 1); o_ = np.argsort(np.isnan(S_[..., 0]), 1); S_ = np.take_along_axis(S_, o_[..., None], 1)[:, :2]; p = np.concatenate([S_[:, 0] + (S_[:, 1] - S_[:, 0]) * t_ for t_ in np.linspace(0, 1, 7)]); p = p[sel(p)]; r = np.array(list(cKDTree(p[:, :2]).query_pairs(1.6))); L_ = cc(sp.coo_matrix((np.ones(len(r)), (r[:, 0], r[:, 1])), (len(p), len(p))), directed=False)[1]; ar = [np.prod(np.ptp(p[L_ == i, :2], 0)) for i in range(L_.max() + 1)]; return p[L_ == int(np.argmax(ar))]
# 머리와 얼굴 부품
FP = pickle.load(open('work/face3.pkl', 'rb'))
for k, p in FP.items(): OUT['Face_' + k if k != 'Head' else 'Head'] = dict(v=ap('head', p['v']), f=p['f'], c=p['c'], keys={a: ap('head', b) for a, b in p.get('keys', {}).items()})
H = OUT['Head']['v']; sec = lambda V, z, h=2.: V[np.abs(V[:, 2] - z) < h]
# 상체: 목깃 가운데를 목 가운데에
tv, tf, tuv = low('torso'); tv = ap('torso', unwarp('torso', tv, tf)); zt = tv[np.abs(tv[:, 0]) < 45, 2].max() - 5; hf = np.asarray(OUT['Head']['f']); s = slic(H, hf, zt, lambda p: np.abs(p[:, 0]) < 45); q = slic(tv, tf, zt, lambda p: np.abs(p[:, 0]) < 60); nc, cy = [(p[:, 1].min() + p[:, 1].max()) / 2 for p in (s, q)]; print('목깃 높이', zt.round(1), '목', np.ptp(s[:, :2], 0).round(1), '목깃', np.ptp(q[:, :2], 0).round(1), 'x', s[:, 0].mean().round(1), ((q[:, 0].min() + q[:, 0].max()) / 2).round(1)); dyt = nc - cy + PR['torso_dy']; tv[:, 1] += dyt; print('목 가운데 깊이', nc.round(1), '상체 옮김', dyt.round(1))
# 몸: 상체 아래 끝에서 자르고, 허리와 두 팔을 상체 단면에 맞춘다
bv, bf, buv = low('body7'); bv = ap('body7', unwarp('body7', bv, bf)); bv[:, 1] += dyt + PR['body_dy']; ZW, ZA = PR['cut_waist'], PR['cut_arm']; UP = 0
Td = np.r_[tv, tv[tf].mean(1), *[tv[tf[:, [i, (i + 1) % 3]]].mean(1) for i in range(3)]]
fx = np.abs(tv[tf][:, :, 0] + 9); tv, tf, tuv = clip(tv, tf, tuv, ZW - 3, True, fx.max(1) < 88); fx = np.abs(tv[tf][:, :, 0] + 9); tv, tf, tuv = clip(tv, tf, tuv, ZA - 3, True, fx.min(1) > 120)
ax = np.abs(bv[bf][:, :, 0]).mean(1); bv, bf, buv = clip(bv, bf, buv, ZW + UP, False, ax < 100); ax = np.abs(bv[bf][:, :, 0]).mean(1); bv, bf, buv = clip(bv, bf, buv, ZA + UP, False, ax >= 100); lab = comp(bv, bf)
from scipy.ndimage import gaussian_filter1d as g1
def env(p, c, nb=96):
    """단면의 바깥 둘레: 각도마다 가장 먼 점"""
    d = p[:, :2] - c; th = np.arctan2(d[:, 1], d[:, 0]); r = np.hypot(d[:, 0], d[:, 1]); b = ((th + np.pi) / (2 * np.pi) * nb).astype(int) % nb; o = np.full(nb, np.nan)
    for i in range(nb):
        if (b == i).any(): o[i] = np.quantile(r[b == i], .9)
    i = np.arange(nb); g = ~np.isnan(o); return g1(np.interp(i, np.r_[i[g] - nb, i[g], i[g] + nb], np.tile(o[g], 3)), 1.3, mode='wrap')
TV, TF_ = tv.copy(), tf.copy(); cnt = np.bincount(lab); drop = np.zeros(len(bv), bool)
for l in np.unique(lab[bv[:, 2] > min(ZW, ZA) - 45]):
    m = lab == l; cx = bv[m][bv[m][:, 2] > min(ZW, ZA) - 45][:, 0].mean()
    if cnt[l] < 900 and 55 < abs(cx + 9) < 125: drop |= m; print('  깃 꼬리는 상체 것을 씀', cnt[l]); continue
    if cnt[l] < 900: continue
    arm = abs(cx) > 112; zs = ZA if arm else ZW; sl_ = (lambda p: (p[:, 0] + 9) * np.sign(cx) > 116) if arm else (lambda p: np.abs(p[:, 0] + 9) < 88); pb = slic(bv, bf[m[bf[:, 0]]], zs - .7, sl_); pt = slic(TV, TF_, zs + .8, sl_)
    if len(pb) < 20: continue
    cb, ct = [(p[:, :2].min(0) + p[:, :2].max(0)) / 2 for p in (pb, pt)]; wb, wt = np.ptp(pb[:, :2], 0), np.ptp(pt[:, :2], 0); print('  덩어리', l, cnt[l], '팔' if arm else '허리', '몸', cb.round(1), wb.round(1), '상체', ct.round(1), wt.round(1))
    L = PR['arm_len' if arm else 'waist_len']; z = bv[m][:, 2]; w = ss(1 - (zs - z) / L)[:, None]; xy = bv[m][:, :2]; xy = xy * (1 - w) + ((xy - cb) * (wt / wb) + ct) * w; rb, rt = env(np.c_[(pb[:, :2] - cb) * (wt / wb) + ct, pb[:, 2]], ct), env(pt, ct); q = rt / rb; d = xy - ct; th = (np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * 96 - .5; ra = np.interp(th, np.arange(-1, 97), np.r_[q[-1], q, q[0]]); w2 = ss(1 - (zs - z) / (25 if arm else 40)); k = 1 + (np.clip(ra, .8, 1.25) * (1 - PR['tuck']) - 1) * w2; bv[m, :2] = ct + d * k[:, None]
bv, bf, buv, _ = pick(bv, bf, buv, ~drop[bf[:, 0]])
OUT['Torso'] = dict(v=tv, f=tf, uv=tuv, img='torso.png'); OUT['Body'] = dict(v=bv, f=bf, uv=buv, img='body7.png')
# 장화 밑창: 앞굽과 뒷굽을 같은 바닥에 닿게
V_ = OUT['Body']['v']; b_ = (np.abs(V_[:, 0]) < 78) & (V_[:, 2] < -1100); zg = V_[b_, 2].min(); yb = V_[b_, 1]; ed = np.linspace(yb.min(), yb.max(), 25); mn_ = np.array([V_[b_ & (V_[:, 1] >= ed[i] - 4) & (V_[:, 1] < ed[i + 1] + 4), 2].min(initial=0) for i in range(24)]); sb = b_ & (V_[:, 1] < np.quantile(yb, .3)) & (V_[:, 2] < -1170) & (np.abs(V_[:, 0] + 3) < 72); zf = np.quantile(V_[sb, 2], .02); V_[sb, 2] = -1170 + (V_[sb, 2] + 1170) * (zg + 1170) / (zf + 1170); V_[sb, 2] = np.maximum(V_[sb, 2], zg); print('밑창', zf.round(1), '바닥', zg.round(1), '앞에서 뒤로 밑면', mn_.round(0)[::3])
# 머리카락
def warp_hair(n, v):
    for q in PR.get(n + '_moves', []):  # [축, 기준 높이, 전환 길이, 양]: 기준보다 아래를 옮긴다
        ax, z0, L, a = q[:4]; v[:, ax] += a * ss((z0 - v[:, 2]) / L)
    if n == 'hairA':  # 앞쪽 곱슬을 원화 길이와 굵기로
        c = PR['curl']; t_ = ((c['z0'] - v[:, 2]) / c['len']).clip(0); w = ss(t_ / .35)
        for sd in (-1, 1):
            m = (v[:, 0] * sd > 25) & (t_ > 0); b = np.array([np.median(v[m & (np.abs(t_ - q) < .12)][:, [0, 1]], 0) if (m & (np.abs(t_ - q) < .12)).sum() > 20 else [np.nan] * 2 for q in np.linspace(0, 1, 9)]); ok = ~np.isnan(b[:, 0]); ax = np.stack([np.interp(t_[m], np.linspace(0, 1, 9)[ok], b[ok, i]) for i in (0, 1)], 1); g = 1 + (c['fat'] - 1) * w[m][:, None]; v[m, :2] = ax + (v[m, :2] - ax) * g; v[m, 0] += sd * c['out'] * w[m]
        v[:, 2] = np.where(t_ > 0, c['z0'] - t_ * c['len'] * (1 + (c['long'] - 1) * (1 - np.exp(-t_ * 4) * .5)), v[:, 2])
    return v
for n in ('hairA', 'hairB'):
    v, f, uv = low(n); v = ap(n, unwarp(n, v, f)); v = warp_hair(n, v)
    if n == 'hairB': f_ = v[f].mean(1); v, f, uv, _ = pick(v, f, uv, ~((f_[:, 2] > PR['hairB_top'])))
    OUT[n] = dict(v=v, f=f, uv=uv, img=n + '.png')
# 올림머리: 오른쪽은 그대로, 왼쪽은 뒤집어서
v, f, uv = low('bun'); b = PR['bun']; k = b['k']; lo, hi = v.min(0), v.max(0); v = (v - [(hi[0]), (lo[1] + hi[1]) / 2, hi[2]]) * [k, k * b['ky'], k] + [b['x'], b['y'], b['z']]; a = np.radians(b['rot']); c0 = v.mean(0); q = v - c0; v = np.c_[q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a), q[:, 2]] + c0
OUT['Bun_L'] = dict(v=v, f=f, uv=uv, img='bun.png'); v2 = v.copy(); v2[:, 0] = 2 * b['mid'] - v2[:, 0]; OUT['Bun_R'] = dict(v=v2, f=f[:, ::-1], uv=uv[:, ::-1], img='bun.png')
# 머리카락 속에 남은 회색 머리통 조각 빼기
from PIL import Image
for n in ('hairA', 'hairB'):
    p = OUT[n]; im = np.asarray(Image.open(f'work/p/{n}.png').convert('RGB')).astype(int); c_ = p['uv'].mean(1); q = im[((1 - c_[:, 1]) * im.shape[0]).astype(int).clip(0, im.shape[0] - 1), (c_[:, 0] * im.shape[1]).astype(int).clip(0, im.shape[1] - 1)]; k = ((q[:, 0] - q[:, 2] > 6) | (q[:, 0] - q[:, 1] > 12) | (q.max(1) > 190)) & (q[:, 0] - q[:, 2] > -4); print(n, '뺀 회색 면', (~k).sum()); p['v'], p['f'], p['uv'], _ = pick(p['v'], p['f'], p['uv'], k)
hd = OUT['Head']
def ear(q): q = q.copy(); a = np.abs(q[:, 0]); w = ss((q[:, 2] + 176) / 7) * (a > 60); q[:, 0] = np.sign(q[:, 0]) * np.where(a > 60, 60 + (a - 60) * (1 - .8 * w), a); return q
hd['v'] = ear(hd['v']); hd['keys'] = {a: ear(b) for a, b in hd['keys'].items()}
# 턱선을 원화의 갸름한 턱에 맞춘다: 높이와 깊이마다 지금 반폭과 원화 반폭의 비로 옆만 줄인다(입과 턱 가운데는 그대로)
from scipy.ndimage import maximum_filter as mxf, gaussian_filter as gsf, map_coordinates as mapc
q_ = hd['v']; q_ = q_[(q_[:, 2] < -150) & (q_[:, 2] > -236)]; zi, yi = ((-150 - q_[:, 2]) / 1.5), ((q_[:, 1] + 95) / 5); W_ = np.zeros((60, 40)); np.maximum.at(W_, (zi.astype(int).clip(0, 59), yi.astype(int).clip(0, 39)), np.abs(q_[:, 0])); W_ = gsf(np.maximum(mxf(W_, 3) * .999, 6), .7)
def jaw(p):
    p = p.copy(); z, y = p[:, 2], p[:, 1]; h = mapc(W_, [((-150 - z) / 1.5 - .5).clip(0, 59), ((y + 95) / 5 - .5).clip(0, 39)], order=1); tf = np.interp(-z, [150, 160, 170, 178, 185.7, 193.2, 200.8, 204, 208.4, 211, 214, 217], [80, 56, 47, 43.9, 40.9, 35.2, 24.8, 20, 12.5, 8.5, 5, 80]); ts = np.interp(-z, [150, 160, 170, 178, 186, 193, 200, 206, 214, 230], [80, 64, 55.5, 50, 46, 37.5, 27.5, 22.5, 22, 40]); b = ss((y + 24) / 14); T = tf * (1 - b) + ts * b; b2 = 1 - ss((y - 12) / 16); r = 1 - (1 - np.minimum(1, T / h)) * b2; p[:, 0] *= 1 - (1 - r) * ss((np.abs(p[:, 0]) / h - .12) / .7); return p
for k_ in [k_ for k_ in OUT if k_ == 'Head' or k_[:4] == 'Face']: OUT[k_]['v'] = jaw(OUT[k_]['v']); OUT[k_]['keys'] = {a: jaw(b) for a, b in OUT[k_].get('keys', {}).items()}
hv = hd['v']; hs = np.maximum(ss((hv[:, 1] + 24) / 7) * ss((hv[:, 2] + 174) / 5), np.maximum(ss((hv[:, 2] + 66) / 7), ss((hv[:, 1] - 8) / 8) * ss((hv[:, 2] + 214) / 5)))[:, None]; an_ = np.arctan2(hv[:, 1], hv[:, 0]) * 26 + hv[:, 2] * .05; st_ = (.5 + .25 * np.sin(an_) + .25 * np.sin(an_ * 2.3 + 1))[:, None]; hc_ = (np.array([.96, .76, .63]) * st_ + np.array([.87, .61, .49]) * (1 - st_)) ** 2.2; SCALP = hs
w = .24 * ss((-207 - hv[:, 2]) / 11)[:, None]; c0 = np.array([s[:, 0].mean(), nc]); hv[:, :2] = c0 + (hv[:, :2] - c0) * (1 - w)
for q in hd['keys'].values(): w = .24 * ss((-207 - q[:, 2]) / 11)[:, None]; q[:, :2] = c0 + (q[:, :2] - c0) * (1 - w)
fh = np.asarray(hd['f']); fn = np.cross(hv[fh[:, 1]] - hv[fh[:, 0]], hv[fh[:, 2]] - hv[fh[:, 0]]); vn = np.zeros_like(hv)
for i in range(3): np.add.at(vn, fh[:, i], fn)
vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9); HA = np.r_[OUT['hairA']['v'], OUT['hairB']['v']]; d_, j_ = cKDTree(HA).query(hv + vn * 3, workers=3); sh = ss(1 - (d_ - 1) / 9) * .55; nk = np.maximum(ss((-vn[:, 2] - .45) / .4) * ss((-180 - hv[:, 2]) / 20) * ss((hv[:, 1] + 56) / 16) * .9, ss((-200 - hv[:, 2]) / 6) * ss((hv[:, 1] + 40) / 9))[:, None]; import scipy.sparse as sp_; f_ = np.asarray(hd['f']); e_ = np.r_[f_[:, [0, 1]], f_[:, [1, 2]], f_[:, [2, 0]]]; A_ = sp_.coo_matrix((np.ones(2 * len(e_)), (np.r_[e_[:, 0], e_[:, 1]], np.r_[e_[:, 1], e_[:, 0]])), (len(hv),) * 2).tocsr(); A_ = sp_.diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_
for _ in range(60): nk = .5 * nk + .5 * (A_ @ nk)  # 턱 밑 그늘의 경계를 부드럽게
sh = sh[:, None]; hd['c'] = (hd['c'] * (1 - SCALP) + hc_ * SCALP) * (1 - sh + sh * np.array([.86, .5, .45])) * (1 - nk + nk * np.array([.57, .37, .34]))
# 왕관
v, f, uv = low('crown'); b = PR['crown']; v = v - (v.min(0) + v.max(0)) / 2; a = np.radians(b['tilt']); v = np.c_[v[:, 0], v[:, 1] * np.cos(a) - v[:, 2] * np.sin(a), v[:, 1] * np.sin(a) + v[:, 2] * np.cos(a)]; v = v * [b['k'], b['k'] * b['ky'], b['k']]; v += [b['x'], b['y'], b['top'] - v[:, 2].max()]; OUT['Crown'] = dict(v=v, f=f, uv=uv, img='crown.png')
# 전체를 원화 윤곽에 맞추기
import os
if os.path.exists('work/p/gw.npz') and '--nogw' not in sys.argv:
    from scipy import ndimage as N
    GG = dict(np.load('work/p/gw.npz'))
    def gw(v, G_): q = [(-v[:, 2] - .5), (v[:, 0] + 422.6 - .5)]; d = [N.map_coordinates(G_[i], q, order=1, mode='nearest') for i in (0, 1)]; v = v.copy(); v[:, 0] += d[1]; v[:, 2] -= d[0]; return v
    for k, p in OUT.items(): g = GG.get(k, GG['body'] if k in ('Torso', 'Body') else GG['body'] * 0); v0 = p['v']; p['v'] = gw(p['v'], g); b_ = (((v0[:, 1] < 40) & (np.abs(v0[:, 0] + 7) < 95)) * ss((-930 - v0[:, 2]) / 30))[:, None] if k == 'Body' else 0; p['v'] = p['v'] * (1 - b_) + gw(v0, GG['boot']) * b_ if k == 'Body' and 'boot' in GG else p['v']; p['keys'] = {a: gw(b, g) for a, b in p.get('keys', {}).items()}
# 앞단추: Pixal3D 단추는 눌러 펴고, 원화 자리에 둥근 단추를 새로 단다. 색은 원화에서 그대로
BTN = [(379.3, 449.5, 5.6), (375.2, 477.8, 6.4), (366.6, 503.2, 7.), (351., 536.6, 7.3), (330.2, 583.7, 7.4), (454.2, 449.9, 5.6), (456., 478.2, 6.4), (464.8, 505., 7.), (478.1, 537.6, 7.3), (492.2, 584.8, 7.4)]
AR = np.asarray(Image.open('ref/queen_original.png').convert('RGB')).astype(float) / 255
from scipy import ndimage as N
def art(x, z): return np.stack([N.map_coordinates(AR[..., i], [-z - .5, x + 422.6 - .5], order=1, mode='nearest') for i in range(3)], 1) ** 2.2
Bv, Bf, Bc, o_ = [], [], [], 0
for bx, by, r in BTN:
    x0, z0 = bx - 422.6, -by; best = None
    for nm in ('Torso', 'Body'):
        V_ = OUT[nm]['v']; d = np.hypot(V_[:, 0] - x0, V_[:, 2] - z0); a = np.where(d < 19)[0]
        if len(a) < 30: continue
        fr = np.quantile(V_[a, 1], .05); lay = a[V_[a, 1] < fr + 16]; an = lay[(d[lay] > 9.5)]
        if len(an) < 12: continue
        M_ = lambda p: np.c_[np.ones(len(p)), p[:, 0] - x0, p[:, 2] - z0, (p[:, 0] - x0) ** 2]; w_ = np.ones(len(an))
        for _ in range(6): co = np.linalg.lstsq(M_(V_[an]) * w_[:, None], V_[an, 1] * w_, rcond=None)[0]; e = V_[an, 1] - M_(V_[an]) @ co; w_ = 1 / (1 + (e / 1.) ** 2)
        inn = lay[d[lay] < 11.5]; w = ss((11.5 - d[inn]) / 3.5); V_[inn, 1] = V_[inn, 1] * (1 - w) + (M_(V_[inn]) @ co) * w
        if best is None or len(inn) > best[0]: best = (len(inn), co)
    co = best[1]; nrm = np.array([co[1], -1, co[2]]); nrm /= np.linalg.norm(nrm); c0 = np.array([x0, co[0], z0]); e1 = np.cross(nrm, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(e1, nrm); e2 = -e2 if e2[2] < 0 else e2; nr, na = 12, 40; P_ = [c0 + nrm * r * .5]; rr = np.linspace(0, 1, nr)[1:]; an = np.linspace(0, 2 * np.pi, na, endpoint=False)
    for q in rr: h = r * (.5 * np.sqrt(max(1 - q ** 2.6, 0)) - .02 * (q == 1) * 10); P_ += [c0 + r * q * (np.cos(t_) * e1 + np.sin(t_) * e2) + nrm * h for t_ in an]
    P_ = np.array(P_); F_ = [[0, 1 + i, 1 + (i + 1) % na] for i in range(na)] + [x for j in range(nr - 2) for i in range(na) for x in ([1 + j * na + i, 1 + (j + 1) * na + i, 1 + (j + 1) * na + (i + 1) % na], [1 + j * na + i, 1 + (j + 1) * na + (i + 1) % na, 1 + j * na + (i + 1) % na])]; F_ = np.array(F_); fn = np.cross(P_[F_[:, 1]] - P_[F_[:, 0]], P_[F_[:, 2]] - P_[F_[:, 0]]); F_ = F_[:, ::-1] if (fn @ nrm).sum() < 0 else F_
    sq = (P_ - c0) * .9 + c0; Bv.append(P_); Bf.append(F_ + o_); Bc.append(art(sq[:, 0], sq[:, 2])); o_ += len(P_)
OUT['Buttons'] = dict(v=np.vstack(Bv), f=np.vstack(Bf), c=np.vstack(Bc))
# 코트 안감: 안쪽 면이 빠진 곳으로 바깥면의 뒤쪽(회색)이 보여서, 뒤판을 살짝 안쪽에 한 겹 더 댄다
p = OUT['Body']; v_, f_ = p['v'], np.asarray(p['f']); c_ = v_[f_].mean(1); n_ = np.cross(v_[f_[:, 1]] - v_[f_[:, 0]], v_[f_[:, 2]] - v_[f_[:, 0]]); n_ /= np.maximum(np.linalg.norm(n_, axis=1, keepdims=True), 1e-9); m_ = (c_[:, 1] > 45) & (np.abs(c_[:, 0] + 5) < 165) & (c_[:, 2] < -640) & (c_[:, 2] > -1165) & (n_[:, 1] > .05); vn_ = np.zeros_like(v_)
for i in range(3): np.add.at(vn_, f_[m_][:, i], n_[m_])
vn_ /= np.maximum(np.linalg.norm(vn_, axis=1, keepdims=True), 1e-9); u_, iv_ = np.unique(f_[m_], return_inverse=True); q_ = v_[u_] - vn_[u_] * 1.6; sh_ = (.8 + .35 * np.sin(q_[:, 0] * .16 + .6 * np.sin(q_[:, 2] * .01)) * .5 + .25 * ss((-760 - q_[:, 2]) / 300))[:, None]; OUT['Lining'] = dict(v=q_, f=iv_.reshape(-1, 3)[:, ::-1], c=(np.array([.29, .075, .055]) * sh_).clip(0, 1) ** 2.2)
# 앞쪽 곱슬: Pixal3D 것은 뭉개져서 잘라 내고, 원화의 자리와 굵기대로 말린 리본을 새로 만든다
p = OUT['hairA']; z_ = p['v'][p['f']]; k = ~((z_[:, :, 2].min(1) < PR.get('cut_curl', -236)) & (np.abs(z_[:, :, 0]).min(1) > 22)); p['v'], p['f'], p['uv'], _ = pick(p['v'], p['f'], p['uv'], k)
def curl(A, R, W, turns, hand, ph):
    n, m = 220, 13; t = np.linspace(0, 1, n); s = np.linspace(0, 1, len(A)); from scipy.interpolate import PchipInterpolator as PI; ax = PI(s, np.array(A))(t); r = PI(s, R)(t); w = PI(s, W)(t); d = np.gradient(ax, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); e1 = np.cross(d, [0, -1., 0]); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(d, e1); th = ph + hand * 2 * np.pi * turns * t; ta = np.minimum(ss(t / .06) * .5 + .5, ss((1 - t) / .05) * .6 + .4); q = np.linspace(-1, 1, m); V, C = [], []
    for sd in (1, -1):  # 바깥 겉과 안쪽 겉
        rad = r[:, None] * (1 + .05 * (1 - q[None] ** 2)) + sd * 1.1 * np.sqrt(np.maximum(1 - q[None] ** 2, 0)); u_ = np.cos(th)[:, None, None] * e1[:, None] + np.sin(th)[:, None, None] * e2[:, None]; V.append(ax[:, None] + u_ * rad[..., None] + d[:, None] * (q[None] * (w * ta)[:, None] / 2)[..., None])
        fr = -u_[..., 1] * np.ones((1, m)); li = np.clip(.5 * fr + .22 - .2 * u_[..., 0] - .3 * q[None], -1, 1); mix_ = ss((t[:, None] * 1.15 - .28 + .12 * q[None]) / .8)[..., None]; hi = np.array([1., .955, .93]) * (1 - mix_) + np.array([1., .87, .94]) * mix_; mid = np.array([.97, .79, .72]) * (1 - mix_) + np.array([.97, .58, .76]) * mix_; dk = np.array([.78, .5, .42]) * (1 - mix_) + np.array([.72, .3, .46]) * mix_
        a = ss((li - .3) / .45)[..., None]; b = ss((.16 - li) / .6)[..., None]; c = mid * (1 - a) + hi * a; c = c * (1 - b * .8) + dk * b * .8; st = (1 - .12 * ss((np.abs(np.sin(q[None] * 7. + .6 + .5 * np.sin(th[:, None] * .7))) - .72) / .28) * ss((np.abs(np.sin(th[:, None] * .5 + 1)) - .1) / .5))[..., None]; ed = 1 - .5 * ss((np.abs(q) - .86) / .14)[None, :, None]; c = c * st * ed; c = c if sd > 0 else dk * (.95 + .25 * a) * ed; C.append(c)
    V, C = np.stack(V), np.stack(C); id_ = np.arange(2 * n * m).reshape(2, n, m); F = []
    for sd in (0, 1): a, b, c, e = id_[sd, :-1, :-1], id_[sd, 1:, :-1], id_[sd, 1:, 1:], id_[sd, :-1, 1:]; F += [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, e], -1).reshape(-1, 3)]
    for j in (0, n - 1): F += [np.stack([id_[0, j, :-1], id_[0, j, 1:], id_[1, j, 1:]], -1), np.stack([id_[0, j, :-1], id_[1, j, 1:], id_[1, j, :-1]], -1)]
    return V.reshape(-1, 3), np.concatenate(F), C.reshape(-1, 3).clip(0, 1) ** 2.2
def bell(S, E, rs, re, di, ph, bul, pink, seed):
    # 원화처럼 비스듬히 벌어진 짧은 통 하나(겉과 속 두 겹). S, E는 시작과 끝 고리의 가운데, di는 그림에서 고리가 향하는 쪽, ph는 앞으로 기운 정도
    n, m = 22, 112; S, E = np.array(S, float), np.array(E, float); di = np.array(di, float); di /= np.linalg.norm(di); N_ = np.array([di[0] * np.sqrt(1 - ph * ph), -ph, di[1] * np.sqrt(1 - ph * ph)]); e1 = np.array([-di[1], 0, di[0]]); e2 = np.cross(N_, e1); t = np.linspace(0, 1, n)[:, None]; th = np.linspace(0, 2 * np.pi, m, endpoint=False)[None]; V, C, K = [], [], []
    for sd in (0, 1):
        r = rs + (re - rs) * t + bul * 4 * t * (1 - t) - sd * 2.4 * (1 - .75 * np.maximum(ss((t - .86) / .14), ss((.1 - t) / .1))); rd = np.cos(th)[..., None] * e1 + np.sin(th)[..., None] * e2; p = S + (E - S) * t[..., None] + rd * r[..., None] + .8 * np.sin(th * 2 + seed)[..., None] * N_ * t[..., None]; nn = rd * (1 - 2 * sd); li = nn @ np.array([-.35, -.62, .7]); hi, md, dk = [np.array(a) * (1 - pink) + np.array(b) * pink for a, b in (([1., .955, .93], [1., .87, .95]), ([.97, .79, .72], [.98, .6, .78]), ([.74, .42, .28], [.68, .2, .32]))]
        ln = (.93 + .07 * np.cos(t * 17 + seed + .5 * np.sin(th + seed)))[..., None]; a, b = ss((li - .35) / .45)[..., None], ss((.1 - li) / .7)[..., None]; c = ((md * (1 - a) + hi * a) * (1 - .7 * b) + dk * .7 * b) * ln if sd == 0 else dk * (.8 + .35 * a) * np.ones((n, m, 1)); rim = ss((t - .9) / .08)[..., None]; c = c * (1 - rim) + (hi * .97) * rim * np.ones((n, m, 1)); V.append(p.reshape(-1, 3)); C.append(c.reshape(-1, 3)); K.append(np.full(n * m, sd))
    id_ = np.arange(2 * n * m).reshape(2, n, m); F = []; nx = lambda x: np.roll(x, -1, -1)
    for sd in (0, 1): a, b, c, d = id_[sd, :-1], id_[sd, 1:], nx(id_[sd, 1:]), nx(id_[sd, :-1]); q = np.r_[np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]; F.append(q if sd == 0 else q[:, ::-1])
    for i_, fl in ((n - 1, 1), (0, -1)): a, b, c, d = id_[0, i_], id_[1, i_], nx(id_[1, i_]), nx(id_[0, i_]); q = np.r_[np.stack([a, b, c], -1), np.stack([a, c, d], -1)]; F.append(q[:, ::fl])
    V, F = np.vstack(V), np.vstack(F); c0 = V[F[:, 0]] - (S + E) / 2; fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); nf = 2 * (n - 1) * m; F = F[:, ::-1] if (np.einsum('ij,ij->i', c0[:nf], fn[:nf])).mean() < 0 else F
    return V, F, np.vstack(C)
B_ = [bell(**x) for x in PR['bells']]; o_ = np.cumsum([0] + [len(x[0]) for x in B_]); v, f, c = np.vstack([x[0] for x in B_]), np.vstack([x[1] + o for x, o in zip(B_, o_)]), np.vstack([x[2] for x in B_])
from PIL import Image as Im_; import scipy.ndimage as nd_
JA = np.asarray(Im_.open('ref/queen_original.png').convert('RGB')).astype('f4') / 255  # 정면에서 보이는 곳은 원화 색을 그대로 옮긴다
vn = np.zeros_like(v); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); [np.add.at(vn, f[:, i], fn) for i in range(3)]; vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9); X_ = np.vstack([v] + [v[f[:, a]] * .5 + v[f[:, b]] * .5 for a, b in ((0, 1), (1, 2), (2, 0))] + [v[f].mean(1)]); G_ = np.full((400, 400), 9e9); np.minimum.at(G_, ((-X_[:, 2]).astype(int), (X_[:, 0] + 200).astype(int)), X_[:, 1]); G_ = nd_.minimum_filter(G_, 2); vis = (v[:, 1] < G_[(-v[:, 2]).astype(int), (v[:, 0] + 200).astype(int)] + 3.2) * ss((-vn[:, 1] - .05) / .3); smp = np.stack([nd_.map_coordinates(JA[..., i], [-v[:, 2] - .5, v[:, 0] + 422.1], order=1) for i in range(3)], 1); ok = ss((smp[:, 0] - .5) / .12); w_ = (vis * ok * PR.get('bell_art', 1.))[:, None]; c = c * (1 - w_) + smp * w_; OUT['Curls'] = dict(v=v, f=f, c=c.clip(0, 1) ** 2.2); print('곱슬 원화색 비율', w_.mean().round(2))
# 속머리 가닥: 뒷머리의 찢긴 가장자리와 구멍 뒤를 받쳐 준다
def lock(A, W, nd, th=5., dark=.86, seed=0):
    from scipy.interpolate import PchipInterpolator as PI; n, m = 90, 33; A = np.array(A, float); t = np.linspace(0, 1, n); s = np.linspace(0, 1, len(A)); ax = PI(s, A)(t); w = PI(s, W)(t); d = np.gradient(ax, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); nd = np.array(nd, float); nd = nd / np.linalg.norm(nd); sd_ = np.cross(d, nd); sd_ /= np.linalg.norm(sd_, axis=1, keepdims=True); nn = np.cross(sd_, d); nn *= np.sign((nn * nd).sum(1))[:, None]; q = np.linspace(-1, 1, m); wv = .06 * np.sin(q[None] * 9 + seed + t[:, None] * 2.2)
    V = ax[:, None] + sd_[:, None] * (q[None] * w[:, None] / 2)[..., None] + nn[:, None] * (th * ((1 - q[None] ** 2) + wv))[..., None]; st = ss((np.sin(q[None] * 5.5 + seed * 1.7 + 1.4 * np.sin(t[:, None] * 3.5 + seed)) * .6 + np.sin(q[None] * 13 + seed + 2 * t[:, None]) * .4 + 1) / 2)[..., None]; c = (np.array([.97, .78, .65]) * st + np.array([.88, .63, .5]) * (1 - st)) * (np.array([1., .93, .88]) * dark if .6 < dark < .8 else np.array([1., .84, .62]) * dark if dark < .6 else dark); i = np.arange(n * m).reshape(n, m); a, b, e, g_ = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
    return V.reshape(-1, 3), np.r_[np.stack([a, b, e], -1).reshape(-1, 3), np.stack([a, e, g_], -1).reshape(-1, 3)], c.reshape(-1, 3).clip(0, 1) ** 2.2
L_ = [lock([[-15, 80, -215], [-15, 84, -255], [-15, 88, -300], [-15, 92, -345]], [90, 100, 110, 110], [0, 1, 0], 10, .74, 3)]
for sd in (-1, 1):
    for A, W, nd, dk_ in (([[66, 34, -150], [72, 42, -205], [84, 50, -258], [104, 60, -312]], [26, 32, 38, 34], (.4, -.9, 0), .95), ([[60, 52, -140], [66, 60, -210], [78, 70, -280], [92, 80, -345]], [36, 42, 46, 42], (.6, -.8, 0), .88)): L_.append(lock([[x * sd, y, z] for x, y, z in A], W, (nd[0] * sd, nd[1], nd[2]), 4, dk_, len(L_)))
def nape(n=50, m=90):  # 목 뒤를 둥글게 감싸는 어두운 속머리
    t = np.linspace(0, 1, n)[:, None]; a = np.linspace(-1.5, 1.5, m)[None]; rx = 55 + 27 * ss(t * 1.1); ry = 46 + 6 * t; wv = 1.6 * np.sin(a * 15 + 1.5 * np.sin(t * 3)) + 1. * np.sin(a * 31 + 2 * t); V = np.stack([-1 + (rx + wv) * np.sin(a), 14 + (ry + wv) * np.cos(a), (-160 - 150 * t) * np.ones((1, m))], -1)
    st = ss((np.sin(a * 15 + 1.5 * np.sin(t * 3) + .6) * .6 + np.sin(a * 31 + 2 * t) * .4 + 1) / 2)[..., None]; e = ss((np.abs(a) - .75) / .7)[..., None] * np.ones((n, 1, 1)); c = (np.array([.56, .36, .2]) * st + np.array([.4, .23, .1]) * (1 - st)) * (1 - e) + (np.array([.95, .75, .62]) * st + np.array([.78, .54, .42]) * (1 - st)) * e; i = np.arange(n * m).reshape(n, m); p, q, r, u = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
    return V.reshape(-1, 3), np.r_[np.stack([p, q, r], -1).reshape(-1, 3), np.stack([p, r, u], -1).reshape(-1, 3)], c.reshape(-1, 3).clip(0, 1) ** 2.2
L_.append(nape())
o_ = np.cumsum([0] + [len(x[0]) for x in L_]); OUT['Locks'] = dict(v=np.vstack([x[0] for x in L_]), f=np.vstack([x[1] + o for x, o in zip(L_, o_)]), c=np.vstack([x[2] for x in L_])); v, c = OUT['Locks']['v'], OUT['Locks']['c']; smp = np.stack([nd_.map_coordinates(nd_.gaussian_filter(JA[..., i], .6), [-v[:, 2] - .5, v[:, 0] + 422.1], order=1) for i in range(3)], 1); w_ = (ss((np.abs(v[:, 0]) - 76) / 9) * ss((smp[:, 0] - .5) / .15) * ss((smp[:, 0] - smp[:, 2] - .06) / .06) * ss((v[:, 2] + 320) / 20) * .85)[:, None]; OUT['Locks']['c'] = c * (1 - w_) + smp.clip(0, 1) ** 2.2 * w_
# 귀걸이 진주
def ball(c, r, n=20):
    th, ph = np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False); T_, P_ = np.meshgrid(th, ph, indexing='ij'); d = np.stack([np.sin(T_) * np.cos(P_), np.sin(T_) * np.sin(P_), np.cos(T_)], -1).reshape(-1, 3); m = 2 * n; i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing='ij'); a, b_, c_, e = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m; F = np.r_[np.c_[a.ravel(), c_.ravel(), b_.ravel()], np.c_[b_.ravel(), c_.ravel(), e.ravel()]]; l = d @ (np.array([-.35, -.75, .56])); t = ss((l + .5) / 1.3)[:, None]; col = np.array([.78, .66, .72]) * (1 - t) + np.array([.99, .95, .96]) * t; hl = np.exp(-((l - 1) / .035) ** 2)[:, None]; col = col * (1 - hl) + hl; return np.array(c) + d * r, F, col ** 2.2
V, F, C = [], [], []; o = 0
for sx in (-1, 1):
    for z, r in PR['ear']['balls']: v, f, c = ball([PR['ear']['mid'] + sx * PR['ear']['x'], PR['ear']['y'], z], r); V.append(v); F.append(f + o); C.append(c); o += len(v)
OUT['Earrings'] = dict(v=np.vstack(V), f=np.vstack(F), c=np.vstack(C)); pickle.dump(OUT, open('work/p/queen.pkl', 'wb')); print('면', sum(len(p['f']) for p in OUT.values()), {k: len(p['f']) for k, p in OUT.items() if len(p['f']) > 3000})
