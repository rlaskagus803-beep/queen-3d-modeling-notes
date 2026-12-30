"""v3 3단계: 허리 이음새 맞추기, 다섯 손가락 손으로 바꾸기, 뭉갠 단추 펴고 새 단추 달기, 각진 겉면 펴기. 결과: work/v3/mid2.pkl"""
import sys, pickle, json, time; sys.path.insert(0, 'scripts'); sys.dont_write_bytecode = True; import numpy as np, glb
SRC = open('scripts/v3b.py', encoding='utf-8').read().split('# 상체')[0]; exec(SRC)
from scipy.ndimage import gaussian_filter1d as g1, map_coordinates as mc
from scipy.sparse.linalg import spsolve, cg
from PIL import Image
M = pickle.load(open('work/v3/mid.pkl', 'rb')); srgb = lambda c: np.clip(c[:, :3], 0, 1) ** (1 / 2.2); pad = lambda c: np.c_[c, np.zeros((len(c), 4))] if c.shape[1] == 3 else c; lin = lambda c: np.clip(c, 0, 1) ** 2.2; AR = np.asarray(Image.open('ref/queen_original.png').convert('RGB')).astype(float) / 255
def vnor(v, f): n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); o = np.zeros_like(v); [np.add.at(o, f[:, i], n) for i in range(3)]; return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
def grow(A, m, k):
    m = m.astype(float)
    for _ in range(abs(k)): m = ((A @ m) > (0 if k > 0 else .999)) * 1. if k > 0 else ((A @ m) > .999) * m
    return m > .5
def fill(c, A, m, bad, it=160):
    """m인 점의 색을 둘레의 깨끗한 색으로 채운다. bad인 점(노란 단추, 금테)은 본보기로 쓰지 않는다"""
    w = (~(m | bad)).astype(float); g = c * w[:, None]; ww = w.copy(); src = w > 0; A = A.tocsr(); ix = np.where(grow(A, m, 12))[0]; S = A[ix][:, ix]; G, Wt = g[ix], ww[ix]; q = src[ix]
    for _ in range(it): G2, W2 = S @ G, S @ Wt; G = np.where(q[:, None], G, G2); Wt = np.where(q, Wt, W2)
    r = G / np.maximum(Wt, 1e-9)[:, None]; c = c.copy(); t = m[ix] & (Wt > 1e-7); c[ix[t]] = r[t]; return c
def solve(v, A, m, ten=.0, al=None):
    """m인 점을 매끈하게 다시 편다. al이 없으면 둘레에 맞춰 새로 잇고, 있으면 원래 자리를 지키면서 잔굴곡만 없앤다"""
    from scipy.sparse.linalg import splu
    n = len(v); Lp = sp.eye(n, format='csr') - A.tocsr(); ix = np.where(grow(A, m, 3))[0]; S = Lp[ix][:, ix].tocsr(); inn = m[ix]; K = (S.T @ S + ten * (S + S.T) * .5)[inn].tocsr(); v = v.copy(); K1 = K[:, inn]
    if al is None: K1 = K1 + 1e-9 * sp.eye(K1.shape[0]); r = -(K[:, ~inn] @ v[ix[~inn]])
    else: K1 = K1 * al + sp.eye(K1.shape[0]); r = v[ix[inn]] - al * (K[:, ~inn] @ v[ix[~inn]])
    v[ix[inn]] = splu(K1.tocsc()).solve(r); return v
# 1. 허리 이음새
T, Bd = M['Torso'], M['Body']; zc = C['cut_waist'] - 1; ct = np.array([-9., -62.]); nb = 120
def env(v, z, h):
    p = v[(np.abs(v[:, 2] - z) < h) & (np.abs(v[:, 0] + 9) < 99)]; d = p[:, :2] - ct; th = np.arctan2(d[:, 1], d[:, 0]); r = np.hypot(*d.T); b = ((th + np.pi) / (2 * np.pi) * nb).astype(int) % nb; o = np.array([np.quantile(r[b == i], .96) if (b == i).sum() > 2 else np.nan for i in range(nb)]); g = ~np.isnan(o); i = np.arange(nb); return g1(np.interp(i, np.r_[i[g] - nb, i[g], i[g] + nb], np.tile(o[g], 3)), 1.2, mode='wrap')
nb = 240; ang = lambda d: ((np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * nb - .5) % nb; at = lambda e, th: np.interp(th, np.arange(-1, nb + 1), np.r_[e[-1], e, e[0]])
eT, eB = env(T['v'], zc, 2.), env(Bd['v'], zc, 3.); print('허리 이음새 차이', np.abs(eT - eB).mean().round(1), np.abs(eT - eB).max().round(1)); lo_ = g1(np.minimum(eT, eB), 2.5, mode='wrap')
for p, L_, tk in ((T, C['rim'][0], -.6), (Bd, C['rim'][1], .3)):  # 둘 다 안쪽 둘레에 맞춰 눌러서, 어느 쪽도 밖으로 삐져나오지 않게 한다
    v = p['v']; w = ss(1 - np.maximum(np.abs(v[:, 2] - zc) - 5, 0) / L_) * ss((102 - np.abs(v[:, 0] + 9)) / 5); d = v[:, :2] - ct; r = np.hypot(*d.T); t = at(lo_, ang(d)) + tk; nr = np.where(r > t, t + (r - t) * .06, r); v[:, :2] = ct + d * (1 + (nr / np.maximum(r, 1e-6) - 1) * w)[:, None]
# 2. 손: 몸에 붙어 나온 여섯 손가락 손을 빼고, 따로 뽑은 다섯 손가락 손을 단다
v, f, c = Bd['v'], Bd['f'], Bd['c']; Lb = comps(v, f); n = np.bincount(Lb[f[:, 0]], minlength=Lb.max() + 1); OLD = {}
for l in np.where(n > 5000)[0]:
    q = v[Lb == l]
    if np.abs(q[:, 0]).max() > 295 and q[:, 2].min() > -700 and n[l] < 60000: OLD[int(np.sign(q[:, 0].mean()))] = (l, q)
bad = np.isin(Lb, [x[0] for x in OLD.values()]); v, f, c = pick(v, f, c, ~bad[f[:, 0]]); hv, hf, hc, _ = glb.load('work/pixalmv_hand_42_1536.glb'); hv = hv.astype(float) * 1000; hc = hc[:, :3].astype(float); W0 = np.array([28., 0., 138.]); ax = np.array([-.36, 0, -.93]); ax /= np.linalg.norm(ax); t = (hv - W0) @ ax; k = (t > 0)[hf].all(1); hv, hf, hc = pick(hv, hf, hc, k); L2 = comps(hv, hf); tip = L2[np.argmin(hv[:, 2])]; hv, hf, hc = pick(hv, hf, hc, L2[hf[:, 0]] == tip); print('손', len(hf), hv.min(0).round(), hv.max(0).round())
def frame(p, sd):
    """손목, 가운뎃손가락 끝, 엄지 끝으로 방향과 크기를 잡는다"""
    z = p[:, 2]; top = p[z > np.quantile(z, .995) - (z.max() - z.min()) * .02].mean(0); far = p[np.argmax(np.linalg.norm(p - top, axis=1))]; a = far - top; l = np.linalg.norm(a); a /= l; r = p - top; s = r - np.outer(r @ a, a); m = ((r @ a) > .2 * l) & ((r @ a) < .75 * l); th = np.where(m)[0][np.argmax(np.linalg.norm(s[m], axis=1))]; b = s[th] / np.linalg.norm(s[th]); return top, a, b, np.cross(a, b), l, np.linalg.norm(s[th])
NEW = []; tt = (hv - W0) @ ax; wr = hv[tt < 40]; hw = wr.mean(0); fh = frame(hv, -1)
for sd, (l, q) in OLD.items():
    top, a, b, e, ln, tw = frame(q, sd); print('  옛 손', sd, top.round(), '길이', ln.round(1), '엄지 폭', tw.round(1), '| 새 손 비율', (fh[4] / fh[5]).round(2), (ln / tw).round(2)); p = hv.copy(); g = hf
    if sd != -1: p = p * [-1, 1, 1]; g = hf[:, ::-1]
    t2, a2, b2, e2, l2, _ = frame(p, sd); Rm = np.stack([a, b, e], 1) @ np.stack([a2, b2, e2], 1).T; s = C['hand'] * ln / l2; x = (p - t2) @ Rm.T * s; dst = q[(q[:, 2] > np.quantile(q[:, 2], .85))].mean(0); src = x[((p - (W0 * [1 if sd == -1 else -1, 1, 1])) @ (ax * [1 if sd == -1 else -1, 1, 1])) < 60].mean(0); x = x - src + dst + a * C['hand_out']; print('  det', np.linalg.det(Rm).round(2)); NEW.append((x, g, hc)); print('  새 손 범위', x.min(0).round(), x.max(0).round(), '옛', q.min(0).round(), q.max(0).round())
o = 0; HV, HF, HC = [], [], []
for x, g, h in NEW: HV.append(x); HF.append(g + o); HC.append(h); o += len(x)
M['Hands'] = dict(v=np.vstack(HV), f=np.vstack(HF), c=pad(np.vstack(HC)))
# 3. 몸에 붙은 단추(노란 작은 덩어리)를 펴고 둘레 색으로 메운다
BTN = [(379.3, 449.5, 5.6), (375.2, 477.8, 6.4), (366.6, 503.2, 7.), (351., 536.6, 7.3), (330.2, 583.7, 7.4), (454.2, 449.9, 5.6), (456., 478.2, 6.4), (464.8, 505., 7.), (478.1, 537.6, 7.3), (492.2, 584.8, 7.4)]
def gold(c): g = srgb(c); return (g[:, 0] > .5) & (g[:, 1] > .36) & (g[:, 2] < .55 * g[:, 0] + .06) & (g[:, 1] > .55 * g[:, 0])
def blobs(v, f, c, mx):
    A = adj(f, len(v)); m = gold(c); g = f[m[f].all(1)]; Lb = comps(v, g); n = np.bincount(Lb[g[:, 0]], minlength=Lb.max() + 1); out = np.zeros(len(v), bool)
    for l in np.where(n > 12)[0]:
        q = Lb == l; e = np.ptp(v[q], 0)
        if e.max() < mx: out |= q
    return A, out
A, m = blobs(v, f, c, C['blob']); m &= (v[:, 2] > -900) & ((np.abs(v[:, 0]) < 190) | (v[:, 2] < -700)); m &= ~((np.abs(v[:, 0]) < 100) & (v[:, 2] < -790) & (v[:, 1] < 40)); cf = np.abs(v[:, 0]) > 190;  # 무릎 살이 금색으로 잘못 잡혀 펴지던 것을 막는다
sp_ = np.zeros(len(v), bool)
for x_, z_ in C['spots']:
    d = np.hypot(v[:, 0] - x_, v[:, 2] - z_); a = np.where(d < 11)[0]; sp_[a[v[a, 1] < np.quantile(v[a, 1], .05) + 12]] = True
m = grow(A, m, 3) | grow(A, sp_, 1); g_ = srgb(c); odd = (np.abs(v[:, 0]) > 120) & (v[:, 2] < -850) & (g_.min(1) > .4); od = grow(A, odd & (v[:, 1] > C['odd_y']), 5); print('엉뚱한 끈 점', od.sum()); m = m | od; print('편 단추 점', m.sum(), '소매', (m & cf).sum()); v = solve(v, A, m, C['ten']); c = fill(c, A, m, grow(A, gold(c), 2)); c[grow(A, m, 2), 6] = 0; gb = srgb(c); lc = (np.abs(v[:, 0]) < 90) & (v[:, 2] < -945) & (v[:, 2] > -1150) & (v[:, 1] < 10) & (gb.max(1) > .3); lc = grow(A, lc, 3) & (v[:, 2] < -942); print('장화 끈 돌기 눕힘', lc.sum()); v = solve(v, A, lc, 0, C['lace'])
def wide(v, f, A, n):
    q = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12); o = np.zeros_like(v); [np.add.at(o, f[:, i], q) for i in range(3)]; o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
    for _ in range(n): o = .4 * o + .6 * (A @ o)
    return o
wn = wide(v, f, A, 40); sw = (np.abs(v[:, 0]) > 60) & (v[:, 2] < -930) & (v[:, 2] > -1165) & (wn[:, 1] < -.3) & (np.linalg.norm(wn, axis=1) > .5); g0 = sw; print('밑단 금무늬 패임 편 점', g0.sum()); v = solve(v, A, g0, 0, C['swirl'])  # 무늬는 그림에 있으니 겉면은 판판하게
ed = (np.abs(v[:, 0]) > 40) & (np.abs(v[:, 0]) < 150) & (v[:, 2] < -600) & (v[:, 2] > -900) & (v[:, 1] < -40) & (grow(A, gold(c), 4)); print('코트 앞단 편 점', ed.sum()); v = solve(v, A, ed, 0, C['edge']); Bd.update(v=v, f=f, c=c)
def near_btn(v, rr, dep=14):
    m = np.zeros(len(v), bool)
    for bx, by, r in BTN:
        d = np.hypot(v[:, 0] - bx + 422.6, v[:, 2] + by); a = np.where(d < rr)[0]
        if len(a) > 20: m[a[v[a, 1] < np.quantile(v[a, 1], .05) + dep]] = True
    return m
tv, tf, tc = T['v'], T['f'], T['c']; A = adj(tf, len(tv)); m = near_btn(tv, 11.5); print('상체 단추 점', m.sum()); tv = solve(tv, A, m, .02); tc[grow(A, m, 1), 6] = 0; T.update(v=tv, c=tc)
# 4. 재질 안쪽의 각진 곳과 잔물결을 편다. 재질 경계(금테, 깃, 끈)는 그대로 둔다
def cls(c): g = srgb(c); mx, mn = g.max(1), g.min(1); return np.where((mx > .72) & (g[:, 1] > .5) & (g[:, 2] > .33), 1, np.where(gold(c), 3, np.where((g[:, 0] > .33) & (g[:, 1] < .4 * g[:, 0] + .03), 2, 0)))
for k, it0, itS, er in (('Torso', 12, 160, 5), ('Body', 6, 26, 3), ('hairA', 8, 0, 0), ('hairB', 5, 0, 0), ('Bun_L', 12, 0, 0), ('Hands', 6, 0, 0)):
    p = M[k]; v, f = p['v'], p['f']; A = adj(f, len(v)); v0 = v.copy(); E = np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1); u, ct_ = np.unique(E[:, 0].astype('i8') * len(v) + E[:, 1], return_counts=True); bd = np.ones(len(v)); u = u[ct_ == 1]; bd[u // len(v)] = 0; bd[u % len(v)] = 0; v = taubin(v, f, bd, it0)
    if itS:
        L_ = cls(p['c']); W = np.zeros(len(v))
        for q in (0, 1, 2):
            m = grow(A, grow(A, L_ == q, 1), -er - 1); W = np.maximum(W, m * {0: 1., 1: 1., 2: .8}[q])
        if k == 'Torso': W *= ss((np.hypot(v[:, 0] + 3, v[:, 2] + 262) - 30) / 10)  # 장미
        else: W *= np.where((np.abs(v[:, 0]) < 85) & (v[:, 2] < -940) & (v[:, 1] < 90), np.where(v[:, 1] < 0, C['boot'], .15), 1)  # 장화 앞은 끈 그림이 있으니 돌기를 눕힌다
        v = taubin(v, f, W * bd, itS)
        if k == 'Torso': m = grow(A, (L_ == 1) | (L_ == 0), -7) & (v[:, 1] < -30) & (np.abs(v[:, 0] + 3) < 92) & (v[:, 2] < -285) & (v[:, 2] > -440) & (np.hypot(v[:, 0] + 3, v[:, 2] + 262) > 34) & (bd > 0); print('  가슴 점', m.sum()); v1 = v.copy(); v = solve(v, A, m, 0, C['chest']); e = v - v1; print('  가슴 옮긴 양', np.linalg.norm(e[m], axis=1).mean().round(2), '앞뒤 평균', e[m, 1].mean().round(3))
    p['v'] = v; print(k, '편 거리', np.linalg.norm(v - v0, axis=1).mean().round(2), np.quantile(np.linalg.norm(v - v0, axis=1), .99).round(2), round(time.time() - t0, 1), flush=True)
def split(v, f, c, reg, L):
    """성근 곳(다리)의 긴 변을 반으로 나눠 그림 경계가 톱니처럼 되지 않게 한다"""
    for _ in range(4):
        E = np.sort(np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1), -1); K = E[..., 0].astype('i8') * len(v) + E[..., 1]; u, iv = np.unique(K, return_inverse=True); iv = iv.reshape(-1, 3); a, b = u // len(v), u % len(v); lo = (np.linalg.norm(v[a] - v[b], axis=1) > L) & reg(v[a]) & reg(v[b])
        if not lo.any(): break
        id_ = np.full(len(u), -1); id_[lo] = len(v) + np.arange(lo.sum()); m = id_[iv]; n = (m >= 0).sum(1); v = np.r_[v, (v[a[lo]] + v[b[lo]]) / 2]; c = np.r_[c, (c[a[lo]] + c[b[lo]]) / 2]; F = [f[n == 0]]; q = n == 3; t, w = f[q], m[q]; F += [np.c_[t[:, 0], w[:, 0], w[:, 2]], np.c_[w[:, 0], t[:, 1], w[:, 1]], np.c_[w[:, 2], w[:, 1], t[:, 2]], w]
        for r in range(3):
            q = (n == 1) & (m[:, r] >= 0); t = np.roll(f[q], -r, 1); w = m[q, r]; F += [np.c_[t[:, 0], w, t[:, 2]], np.c_[w, t[:, 1], t[:, 2]]]
            q = (n == 2) & (m[:, r] < 0); t = np.roll(f[q], -r, 1); w1, w2 = m[q, (r + 1) % 3], m[q, (r + 2) % 3]; F += [np.c_[t[:, 2], w2, w1], np.c_[t[:, 0], t[:, 1], w1], np.c_[t[:, 0], w1, w2]]
        f = np.vstack(F)
    return v, f, c
p = M['Body']; n0 = len(p['f']); p['v'], p['f'], p['c'] = split(p['v'], p['f'], p['c'], lambda q: (np.abs(q[:, 0]) < 100) & (q[:, 2] < -780) & (q[:, 1] < 60), 1.8); print('다리 쪼갬', n0, len(p['f']))
a_, b_ = M['hairA'], M['hairB']; va = a_['v']; d, j = cKDTree(b_['v']).query(va, distance_upper_bound=16, workers=8); w = ss((14 - np.where(np.isfinite(d), d, 99)) / 6) * ss((va[:, 1] + 25) / 20) * ss((va[:, 2] + 190) / 20); A = adj(a_['f'], len(va)); [w := .5 * w + .5 * (A @ w) for _ in range(30)]; a_['v'] = va - vnor(va, a_['f']) * (w * C['tuckA'])[:, None]; print('뒷머리 밑으로 넣은 앞머리 점', (w > .5).sum())
b = M['Bun_L']; mid = json.load(open('scripts/asm_par.json'))['bun']['mid']; M['Bun_R'] = dict(v=np.c_[2 * mid - b['v'][:, 0], b['v'][:, 1:]], f=b['f'][:, ::-1], c=b['c'])
# 5. 새 단추와 소매 진주
def art(x, z): return np.stack([mc(AR[..., i], [-z - .5, x + 422.1], order=1, mode='nearest') for i in range(3)], 1) ** 2.2
def dome(c0, nr_, r, h, nr=3, na=12):
    e1 = np.cross(nr_, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(nr_, e1); a = np.linspace(0, 2 * np.pi, na, endpoint=False); P = [c0 + nr_ * h]
    for i in range(1, nr + 1): t = i / nr * np.pi / 2; P += [c0 + r * np.sin(t) * (np.cos(x) * e1 + np.sin(x) * e2) + nr_ * (h * np.cos(t) - (.8 if i == nr else 0)) for x in a]
    F = [[0, 1 + i, 1 + (i + 1) % na] for i in range(na)] + [y for j in range(nr - 1) for i in range(na) for y in ([1 + j * na + i, 1 + (j + 1) * na + i, 1 + (j + 1) * na + (i + 1) % na], [1 + j * na + i, 1 + (j + 1) * na + (i + 1) % na, 1 + j * na + (i + 1) % na])]; P, F = np.array(P), np.array(F); n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); return P, F[:, ::-1] if (n @ nr_).sum() < 0 else F
AV = np.r_[M['Torso']['v'], M['Body']['v']]; AN = np.r_[vnor(M['Torso']['v'], M['Torso']['f']), vnor(M['Body']['v'], M['Body']['f'])]; Bv, Bf, Bc, o = [], [], [], 0
CUF = [(172.3, 534., 3.6), (168., 545.5, 3.8), (158.5, 557., 4.2), (659.7, 537., 3.8), (665.3, 547.3, 4.), (672.7, 558.8, 4.3)]
for j, (bx, by, r) in enumerate(BTN):
    x0, z0 = bx - 422.6, -by
    if j < len(BTN):
        d = np.hypot(AV[:, 0] - x0, AV[:, 2] - z0); a = np.where((d < 10) & (AN[:, 1] < .2))[0]; a = a[AV[a, 1] < np.quantile(AV[a, 1], .1) + 10]; X = np.c_[np.ones(len(a)), AV[a, 0] - x0, AV[a, 2] - z0]; co = np.linalg.lstsq(X, AV[a, 1], rcond=None)[0]; nn = np.array([co[1], -1, co[2]]); nn /= np.linalg.norm(nn); c0 = np.array([x0, co[0], z0]); h = r * .62
    else:
        d = np.hypot(AV[:, 0] - x0, AV[:, 2] - z0); a = np.where((d < 7) & (AN[:, 1] < .1) & (AN[:, 0] * np.sign(x0) > -.1))[0]; y = np.median(AV[a, 1]) if len(a) else np.nan; a = a[np.argsort(np.abs(AV[a, 1] - y))[:60]]; c0 = AV[a].mean(0); nn = AN[a].mean(0); nn /= np.linalg.norm(nn); h = r * .95
    P, F = dome(c0, nn, r, h); q = (P - c0) @ np.stack([np.cross(nn, [0, 0, 1.]) / np.linalg.norm(np.cross(nn, [0, 0, 1.])), [0, 0, 1.]], 1); col = art(x0 + q[:, 0] * .85 * (1 if j < len(BTN) else .8), z0 + q[:, 1] * .85); print('  단추', j, len(a), c0.round(1), nn.round(2)); Bv.append(P); Bf.append(F + o); Bc.append(col); o += len(P)
M['Buttons'] = dict(v=np.vstack(Bv), f=np.vstack(Bf), c=pad(np.vstack(Bc))); p_ = M['Torso']; l_ = comps(p_['v'], p_['f']); zm = np.full(l_.max() + 1, 9e9); np.minimum.at(zm, l_, p_['v'][:, 2]); bd = zm[l_] < -520  # 상체에서 떨어져 치마 위에 검은 줄로 남은 부스러기
if bd.sum() < 3000: p_['f'] = p_['f'][~bd[p_['f']].any(1)]; print('부스러기 점', bd.sum())
import scipy.ndimage as N; from PIL import Image  # 코트 밑단 금무늬 사이로 뚫린 작은 구멍을 얇은 판으로 메운다(색은 원화)
v, f = M['Body']['v'], np.asarray(M['Body']['f']); q = np.r_[v, v[f].mean(1)]; x0, z0, W_, H_ = -360, -930, 720, 240; D = np.full((H_, W_), 999., 'f4'); i, j = (z0 - q[:, 2]).astype(int), (q[:, 0] - x0).astype(int); g = (i >= 0) & (i < H_) & (j >= 0) & (j < W_); np.minimum.at(D, (i[g], j[g]), q[g, 1]); D = N.grey_opening(D, 3); Dm = N.median_filter(D, 45); Pm = np.abs(D - Dm) < 9; Pm = N.binary_opening(Pm, iterations=1); ho = N.binary_fill_holes(Pm) & ~Pm; lb, nl = N.label(ho); sz = np.bincount(lb.ravel()); XX = np.abs(np.arange(W_) + x0)[None]; ho &= (sz[lb] < 420) & (sz[lb] > 6) & (XX > 170) & (XX < 295) & ((np.arange(W_) + x0)[None] < 236) & (np.arange(H_)[:, None] > 90) & (np.arange(H_)[:, None] < 200) & (D > Dm + 9); print('메운 구멍', len(np.unique(lb[ho])), '넓이', ho.sum())
hd = N.binary_dilation(ho, iterations=2) & (np.abs(Dm) < 300); w_ = Pm.astype('f4'); Ds = N.gaussian_filter(np.where(Pm, D, 0), 5) / np.maximum(N.gaussian_filter(w_, 5), 1e-3) + 1.2; st = 2; vi_, V_, F_ = {}, [], []; AI = np.asarray(Image.open('ref/queen_original.png').convert('RGB')).astype(float) / 255
def vid(a, b):
    if (a, b) not in vi_: vi_[a, b] = len(V_); V_.append((b + x0, Ds[min(a, H_ - 1), min(b, W_ - 1)], z0 - a))
    return vi_[a, b]
for a in range(0, H_ - st, st):
    for b in range(0, W_ - st, st):
        if hd[a:a + st, b:b + st].any(): p0, p1, p2, p3 = vid(a, b), vid(a, b + st), vid(a + st, b + st), vid(a + st, b); F_ += [(p0, p3, p2), (p0, p2, p1)]
V_ = np.array(V_, float); F_ = np.array(F_, int); cp = np.stack([N.map_coordinates(N.gaussian_filter(AI[..., i], .7), [-V_[:, 2], V_[:, 0] + 422.6], order=1) for i in range(3)], 1) ** 2.2; bp = M['Buttons']; bc = np.zeros((len(V_), bp['c'].shape[1])); bc[:, :3] = cp; bp['f'] = np.r_[np.asarray(bp['f']), F_ + len(bp['v'])]; bp['v'] = np.r_[bp['v'], V_]; bp['c'] = np.r_[bp['c'], bc]; print('덧댄 면', len(F_))
pickle.dump(M, open('work/v3/mid2.pkl', 'wb')); print({k: len(p['f']) for k, p in M.items()}, round(time.time() - t0, 1))
