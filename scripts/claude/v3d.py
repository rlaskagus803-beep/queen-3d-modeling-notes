"""v3 4단계: 점마다 얼마나 보이는지 재고, 색을 원화에 맞춘 v2의 색감으로 바꾸고, 안쪽을 그늘지게 한다. 결과: work/v3/hi.pkl (v,f,c,vis,front)"""
import sys, pickle, json, time; sys.path.insert(0, 'scripts'); sys.dont_write_bytecode = True; import numpy as np, scipy.ndimage as N
exec(open('scripts/v3b.py', encoding='utf-8').read().split('# 상체')[0]); from PIL import Image
srgb = lambda c: np.clip(c, 0, 1) ** (1 / 2.2); M = pickle.load(open('work/v3/mid2.pkl', 'rb')); Q = pickle.load(open('work/p/queen2.pkl', 'rb')); ALL = dict(M); ALL.update({k: Q[k] for k in Q if k not in M and k not in ('Lining', 'Slit', 'Locks')})
def vnor(v, f): n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); o = np.zeros_like(v); [np.add.at(o, f[:, i], n) for i in range(3)]; return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
K = list(ALL); X = np.vstack([ALL[k]['v'] for k in K]).astype('f4'); of = np.cumsum([0] + [len(ALL[k]['v']) for k in K]); NR = np.vstack([vnor(ALL[k]['v'], np.asarray(ALL[k]['f'])) for k in K]).astype('f4'); big_ = [k for k in K if len(ALL[k]['f']) < 60000]; S = np.vstack([X] + [ALL[k]['v'][np.asarray(ALL[k]['f'])].mean(1) for k in K if k in big_ or k in ('Body',)]).astype('f4'); vis = np.zeros(len(X), 'f4'); n = 0; front = None
D_ = [(a, e) for e in (-70, -40, -15, 10, 35, 65) for a in np.arange(0, 360, 40 if abs(e) < 60 else 90) + (e % 7) * 4] + [(0, 0)]
for az, el in D_:
    a, e = np.radians(az), np.radians(el); d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], 'f4'); r = np.array([np.cos(a), np.sin(a), 0], 'f4'); u = np.cross(d, r).astype('f4'); px = lambda q: (((q @ r + 700) * .5).astype(int), ((q @ u + 1600) * .5).astype(int)); Z = np.full((700, 1600), -9e9, 'f4'); i, j = px(S); o = np.argsort(S @ d); Z[i[o], j[o]] = (S @ d)[o]; Z = N.grey_closing(Z, 3); i, j = px(X); s = (X @ d) > Z[i, j] - 4.5; vis += s; n += 1
    if (az, el) == (0, 0): front = s
vis /= n; print('보이는 정도', n, round(time.time() - t0, 1)); OUT = {}
def tex(p):
    if not p.get('img'): return np.r_[p['v'], p['v'][np.asarray(p['f'])].mean(1)], np.r_[srgb(np.asarray(p['c'])[:, :3]), srgb(np.asarray(p['c'])[:, :3])[np.asarray(p['f'])].mean(1)]
    im = np.asarray(Image.open(f"work/p/{p['img']}").convert('RGB')).astype('f4') / 255; uv = np.asarray(p['uv']); h, w = im.shape[:2]; sm = lambda q: im[((1 - q[..., 1]) * h).astype(int).clip(0, h - 1), (q[..., 0] * w).astype(int).clip(0, w - 1)]; f = np.asarray(p['f']); v = p['v']; b = np.array([[1 / 3] * 3, [.8, .1, .1], [.1, .8, .1], [.1, .1, .8]]); return np.concatenate([np.einsum('i,jik->jk', q, v[f]) for q in b]), np.concatenate([sm(np.einsum('i,jik->jk', q, uv)) for q in b])
def grade(a, b, w, x, sg=(.24, .1, .05), g=25):
    """비슷한 색끼리 짝지은 평균으로 색을 바꾸는 표를 만든다(a의 색 -> b의 색)"""
    ix = (a * (g - 1)).round().astype(int).clip(0, g - 1); H = np.zeros((g,) * 3); T = np.zeros((g,) * 3 + (3,)); np.add.at(H, tuple(ix.T), w); np.add.at(T, tuple(ix.T), (b - a) * w[:, None]); F = np.zeros_like(T)
    H0 = np.minimum(H, np.quantile(H[H > 0], .8)); T *= (H0 / np.maximum(H, 1e-9))[..., None]
    for s in sg: q = s * (g - 1); h = N.gaussian_filter(H0, q); t = np.stack([N.gaussian_filter(T[..., i], q) for i in range(3)], -1) / np.maximum(h, 1e-12)[..., None]; al = np.clip(h / (h[H > 0].mean() * .12), 0, 1)[..., None]; F = F * (1 - al) + t * al
    return np.clip(x + np.stack([N.map_coordinates(F[..., i], (x * (g - 1)).T, order=1) for i in range(3)], 1), 0, 1)
def cls(g): mx, mn = g.max(1), g.min(1); gd = (g[:, 0] > .5) & (g[:, 1] > .36) & (g[:, 2] < .6 * g[:, 0] + .04) & (g[:, 1] > .55 * g[:, 0]); return np.where((mx > .7) & (g[:, 1] > .48) & (g[:, 2] > .42), 1, np.where(gd, 3, np.where((g[:, 0] > .3) & (g[:, 1] < .45 * g[:, 0] + .02), 2, np.where((mx < .4) & (g[:, 0] - g[:, 1] < .13), 0, 4))))
GR = dict(Torso=('Torso', 'Body'), Body=('Torso', 'Body'), hairA=('hairA',), hairB=('hairB', 'hairA'), Bun_L=('Bun_L',), Bun_R=('Bun_R',)); PAIR = {}
AR = np.asarray(Image.open('ref/queen_original.png').convert('RGB')).astype('f4') / 255; AB = np.stack([N.gaussian_filter(AR[..., i], 1.2) for i in range(3)], -1); XA = np.vstack([X] + [ALL[k]['v'][np.asarray(ALL[k]['f'])].mean(1) for k in K]).astype('f4'); FZ = np.full(AR.shape[:2], 9e9, 'f4'); i, j = (-XA[:, 2]).astype(int), (XA[:, 0] + 422.6).astype(int); g_ = (i >= 0) & (i < FZ.shape[0]) & (j >= 0) & (j < FZ.shape[1]); np.minimum.at(FZ, (i[g_], j[g_]), XA[g_, 1]); FZ = N.grey_opening(FZ, 3)
def depth(a, b, d, q=None):
    """한 방향에서 보아 맨 앞에 있는 점인지"""
    i, j = (XA[:, a] - XA[:, a].min()).astype(int), (XA[:, b] - XA[:, b].min()).astype(int); Z = np.full((i.max() + 1, j.max() + 1), 9e9, 'f4'); np.minimum.at(Z, (i, j), XA[:, 1 if a == 0 else 0] * d); Z = N.grey_opening(Z, 3); i, j = (X[:, a] - XA[:, a].min()).astype(int), (X[:, b] - XA[:, b].min()).astype(int); return X[:, 1 if a == 0 else 0] * d < Z[i, j] + 2.5
SEEN = depth(0, 2, 1) | depth(0, 2, -1) | depth(1, 2, 1) | depth(1, 2, -1); del XA
TX = {}
# v2를 앞에서 찍은 그림(상체와 몸만): 단추를 펴거나 찢긴 자리를 이어서 v2 그림을 못 옮기는 앞면에 비춘다
F2 = np.asarray(Image.open('work/v3/front2_0.png').convert('RGBA')).astype('f4') / 255; FS = 3600 / 1240; FZ2 = np.full((1240, 1000), 9e9, 'f4')
for k_ in ('Torso', 'Body'):
    t_ = Q[k_]['v'][np.asarray(Q[k_]['f'])]; q_ = [Q[k_]['v'], t_.mean(1)]; e_ = np.linalg.norm(t_ - np.roll(t_, 1, 1), axis=2).max(1)
    for lo_, hi_, n_ in ((1.2, 5, 5), (5, 20, 20), (20, 200, 60)): b_ = np.array([(i, j, n_ - i - j) for i in range(n_ + 1) for j in range(n_ + 1 - i)]) / n_; q_.append(np.einsum('si,fij->fsj', b_, t_[(e_ >= lo_) & (e_ < hi_)]).reshape(-1, 3))  # 큰 면은 촘촘히 찍어 앞뒤를 잰다
    q_ = np.vstack(q_); np.minimum.at(FZ2, ((-q_[:, 2]).astype(int).clip(0, 1239), (q_[:, 0] + 500).astype(int).clip(0, 999)), q_[:, 1])
FZ2 = N.grey_opening(FZ2, 3)
def tx(k):
    n = dict(Body='body7', Torso='torso', Bun_L='bun', Bun_R='bun').get(k, k)
    if n not in TX: q = np.load(f'work/v3/tx_{n}.npz'); TX[n] = (q['x'], q['n'], q['c'].astype('f4') / 255)
    return TX[n]
HC_ = np.r_[tx('hairB')[2][::40], tx('hairA')[2][::40]]
def hair(x, vi):
    """머리색: 밝기 순서는 그대로 두고, 금발과 분홍의 색표를 원화 머리에서 가져온다"""
    L = x @ np.array([.3, .59, .11]); t = ss((x[:, 2] - x[:, 1] + .13) / .2); o = 0
    for (x0, x1, y0, y1), w in ((C['blond'], 1 - t), (C['pink'], t)):
        a = HC_[(ss((HC_[:, 2] - HC_[:, 1] + .13) / .2) > .5) == (w is t)]; l = a @ np.array([.3, .59, .11]); h = (l > .5) & (a[:, 0] > .74) & (a[:, 0] - a[:, 2] > -.02); a, l = a[h], l[h]; r = np.argsort(l); a = N.uniform_filter1d(a[r], max(len(a) // 25, 3), axis=0, mode='nearest'); m = (w > .6) & (vi > .08); qs = np.linspace(0, 1, 101); qx = np.quantile(L[m], qs) + np.arange(101) * 1e-7; pos = C['pal'][0] + (C['pal'][1] - C['pal'][0]) * np.interp(L, qx, qs); pal = np.stack([np.interp(pos, np.linspace(0, 1, len(a)), a[:, i]) for i in range(3)], 1); o = o + pal * w[:, None]; print('   머리 색표', h.sum(), a[[0, len(a) // 2, -1]].round(2).tolist())
    return o
for k in GR:
    m = K.index(k); s = slice(of[m], of[m + 1]); v, nr = X[s], NR[s]; x = srgb(M[k]['c'][:, :3]); xs, cs = tex(Q[k]); T = cKDTree(xs); sub = np.arange(0, len(v), 4); sub = sub[vis[s][sub] > .12]; d, j = T.query(v[sub], distance_upper_bound=3., workers=8); ok = np.isfinite(d); ok[ok] &= (cls(x[sub][ok]) == cls(cs[j[ok]])) if k in ('Torso', 'Body') else True; w = np.where(front[s][sub][ok] & (nr[sub][ok, 1] < -.3), 1., .12); PAIR[k] = (x[sub][ok], cs[j[ok]], w); print(k, '짝', ok.sum(), '바꾸기 전', np.average(PAIR[k][0], 0, w).round(2), '뒤', np.average(PAIR[k][1], 0, w).round(2))
def thick(k):
    p = M[k]; v, nr = p['v'], vnor(p['v'], p['f']); T = cKDTree(np.c_[v, nr * 5]); d, _ = T.query(np.c_[v, -nr * 5], distance_upper_bound=C['thin'] + 2, workers=8); g = np.where(np.isfinite(d), np.clip((C['thin'] - d) / 2, 0, C['thin'] / 2), 0); A = adj(p['f'], len(v)); [g := np.maximum(g * .5 + .5 * (A @ g), .9 * g) for _ in range(4)]; [g := .5 * g + .5 * (A @ g) for _ in range(10)]; q = nr.copy(); [q := .5 * q + .5 * (A @ q) for _ in range(6)]; q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9); p['v'] = v + q * g[:, None]; print(k, '얇아서 벌린 점', (g > .4).mean().round(2), '벌린 양', g[g > .4].mean().round(2))
for k in ('Body', 'Torso', 'hairB'): thick(k)
for k in M:
    m = K.index(k); s = slice(of[m], of[m + 1]); x = srgb(M[k]['c'][:, :3]); v = X[s]; vi = vis[s]
    if k in GR: a, b, w = [np.concatenate([PAIR[q][i] for q in GR[k]]) for i in range(3)]; y = hair(x, vi) if k in ('hairA', 'hairB') else grade(a, b, w, x)
    else: y = x
    if k in ('Torso', 'Body'):
        br = ss((x[:, 1] - x[:, 2] - .015) / .04) * ss((x[:, 0] - x[:, 1] - .05) / .1) * (1 - ss((x[:, 1] - .62 * x[:, 0] - .02) / .08) * (x[:, 2] < .45)) * ss((x[:, 0] - .18) / .1); sk = x * np.array([.95, .93, 1.06]) + np.array([.02, .02, .03]); A = adj(M[k]['f'], len(v)); nb = (cls(x) == 1).astype(float)
        for _ in range(40): nb = np.maximum(nb, (A @ nb) * .97)
        br *= ss((nb - .3) / .3) * (cls(x) != 1) * (cls(x) != 3); y = y * (1 - br[:, None]) + sk * br[:, None]; print(k, '살 그늘 점', (br > .5).sum())
    if k in ('Torso', 'Body', 'hairB', 'hairA'):
        A = adj(M[k]['f'], len(v)); q = vi.astype(float); [q := .5 * q + .5 * (A @ q) for _ in range(12)]; fl = np.where(cls(y) == 1, .86, C['ao']); [fl := .5 * fl + .5 * (A @ fl) for _ in range(4)]; sh = fl + (1 - fl) * ss(q / C['ao_v']); y = y * (sh[:, None] ** np.array([.85, 1.1, 1.05]))
        if k[:4] == 'hair': h_ = vi < .05; g_ = np.where(vi > .15)[0]; y[h_] = y[g_[cKDTree(v[g_]).query(v[h_], workers=8)[1]]]  # 속에 묻힌 면은 가장 가까운 겉면 색
    fm = np.zeros(len(v))
    if k in GR and k != 'hairB':  # 원화를 앞에서 그대로 비출 곳: 앞에서 보이고, 앞을 향하고, 원화와 색 종류가 맞는 곳
        q = lambda im: np.stack([N.map_coordinates(im[..., i], [-v[:, 2] - .5, v[:, 0] + 422.1], order=1, mode='nearest') for i in range(3)], 1); fr = (v[:, 1] < FZ[(-v[:, 2]).astype(int).clip(0, FZ.shape[0] - 1), (v[:, 0] + 422.6).astype(int).clip(0, FZ.shape[1] - 1)] + 2.5); fc_ = NR[s][:, 1] < -.05; dc = np.linalg.norm(q(AB) - y, axis=1); SK = N.binary_erosion((cls(AR.reshape(-1, 3)) == 1).reshape(AR.shape[:2]) & (AR.mean(-1) > .6), iterations=3); so = SK[(-v[:, 2]).astype(int).clip(0, AR.shape[0] - 1), (v[:, 0] + 422.6).astype(int).clip(0, AR.shape[1] - 1)] | (cls(x) != 1); m0 = fr * so * ss((-NR[s][:, 1] - .12) / .3) * ss((C['ov_c'] + .25 * (cls(x) == 1) - dc) / .12); A = adj(M[k]['f'], len(v)); fm = m0.astype(float); [fm := .5 * fm + .5 * (A @ fm) for _ in range({'Body': 9, 'hairA': 14}.get(k, 12))]; fm = ss((fm - .3) / .45) * (m0 > .02); print(k, '원화 얹는 비율(앞에서 보이는 면)', (fm > .5)[fr & fc_].mean().round(2), '색 차이', np.median(dc[fr & fc_]).round(2))
    mv = np.zeros(len(v)); r_ = M[k]['c']
    if k in GR:  # v2에 입혔던 그림을 같은 자리에 그대로 옮긴다(윤기, 금장식, 장미, 끈). 찢겨 지워졌던 곳은 다듬은 색으로 잇는다
        tx_, tn, tc = tx(k); st = max(len(tx_) // 1800000, 1); A = adj(M[k]['f'], len(v)); rn = vnor(r_[:, 3:6], M[k]['f']); rn = rn if k != 'Bun_R' else -rn; [rn := .4 * rn + .6 * (A @ rn) for _ in range(2)]; un = .01 if k[:3] == 'Bun' else 1.; T = cKDTree(np.c_[tx_[::st] / un, tn[::st] * 3]); d, j = T.query(np.c_[r_[:, 3:6] / un, rn * 3].astype('f4'), k=3, distance_upper_bound=14, workers=8); lgz = (np.abs(v[:, 0]) < 90) & (v[:, 2] < -780) & (v[:, 2] > -1150) & (k == 'Body'); ok = (d[:, 0] < np.where(lgz, 14, C['tx_d'])) & (r_[:, 6] > .99); j = np.minimum(j, T.n - 1); ok &= (tn[::st][j[:, 0]] * rn).sum(1) > 0; w = 1 / (np.where(np.isfinite(d), d, 99) ** 2 + .05); w /= w.sum(1, keepdims=True); c2 = np.einsum('ij,ijk->ik', w, tc[::st][j]); sk = cls(y) == 1; LS = np.zeros(len(v), bool)
        if k == 'Body':  # 다리 살은 v2의 살색에서만 가져온다
            q = np.where((np.abs(tx_[:, 0]) < 110) & (tx_[:, 2] < -760) & (tx_[:, 2] > -960) & (tc[:, 0] > .72) & (tc[:, 1] > .62) & (tc[:, 2] > .58))[0]; LS = lgz & (v[:, 2] > -945) & ((cls(x) == 1) | sk); z = np.where(LS)[0]; dq, jq = cKDTree(tx_[q]).query(r_[z, 3:6], k=3, workers=8); wq = 1 / (dq ** 2 + .05); wq /= wq.sum(1, keepdims=True); c2[z] = np.einsum('ij,ijk->ik', wq, tc[q[jq]]); LS[z] = dq[:, 0] < 30; ok |= LS; print('  다리 살 점', LS.sum(), 'v2 살 칸', len(q))
        okf = ok.astype(float); bl = c2 * okf[:, None]; bw = okf.copy()
        for _ in range(6): bl = .5 * bl + .5 * (A @ bl); bw = .5 * bw + .5 * (A @ bw)
        bl /= np.maximum(bw, 1e-6)[:, None]; s2 = (bl[:, 0] > .55) & (bl.mean(1) > .42) & (bl[:, 0] - bl[:, 2] < .5)
        if k in ('Torso', 'Body'): ok &= LS | ~(sk & ~s2) & ~(s2 & np.isin(cls(y), (0, 2)) & ((A @ sk.astype(float)) < .01))
        ok &= LS | (k not in ('Torso', 'Body')) | front[s] | SEEN[s] | (vi > .38) | (np.linalg.norm(c2 - y, axis=1) < .28)  # 옷 속처럼 v2 색이 엉터리였던 곳은 다듬은 색을 쓴다
        if k == 'Body': lg = front[s] & (np.abs(v[:, 0]) < 85) & (v[:, 2] < -800) & (v[:, 2] > -940) & (v[:, 1] < 0); print('  다리 앞', lg.sum(), '거리', np.isfinite(d[lg, 0]).mean().round(2), '표시', (r_[lg, 6] > .99).mean().round(2), '방향', ((tn[::st][j[:, 0]] * rn).sum(1) > 0)[lg].mean().round(2), '살', sk[lg].mean().round(2), s2[lg].mean().round(2), '합격', ok[lg].mean().round(2))
        e = ok.astype(float); [e := np.minimum(e, 1 - np.clip((A @ (1 - e)) * 3, 0, 1)) for _ in range(2 if k[:4] == 'hair' else 1)]; [e := .5 * e + .5 * (A @ e) for _ in range({'Body': 4}.get(k, 12))]; e0 = e.copy(); [e0 := .5 * e0 + .5 * (A @ e0) for _ in range(90 if k == 'Body' else 24)]; e = np.where((lgz & sk) | ((k == 'Torso') & sk), np.minimum(e, e0), e); mv = ss((e - .45) / .5) * ok
        fv = np.zeros(len(v))
        if k in ('Torso', 'Body'):
            pc = [1800 - (v[:, 2] + 620) * FS - .5, v[:, 0] * FS + 1350 - .5]; q = np.stack([N.map_coordinates(F2[..., i], pc, order=1, mode='nearest') for i in range(4)], 1); fr6 = v[:, 1] < FZ[(-v[:, 2]).astype(int).clip(0, FZ.shape[0] - 1), (v[:, 0] + 422.6).astype(int).clip(0, FZ.shape[1] - 1)] + 6; hit = fr6 & (NR[s][:, 1] < -.12) & (np.abs(v[:, 1] - FZ2[(-v[:, 2]).astype(int).clip(0, 1239), (v[:, 0] + 500).astype(int).clip(0, 999)]) < 18) & (q[:, 3] > .99); g = hit.astype(float); [g := np.minimum(g, .5 * g + .5 * (A @ g)) for _ in range(3)]; lk = LS & (v[:, 1] < 40); hit &= ~lk | (NR[s][:, 1] < -.3); g3 = (hit & lk).astype(float); [g3 := .5 * g3 + .5 * (A @ g3) for _ in range(40)]; g = np.where(lk, np.minimum(g3 * 1.1, hit), g); bt = (np.abs(v[:, 0]) < 90) & (v[:, 2] < -790) & (v[:, 2] > -1140); g2 = ss((g - .3) / .5) * hit; mv = np.where(bt, mv * (1 - g2), mv); fv = g2; y = y * (1 - fv[:, None]) + q[:, :3] * fv[:, None]; fm = fm * (1 - fv); print(k, '앞 그림으로 메운 점', (fv > .5).sum())
        if k == 'Body':  # 다리 살: 앞에서 본 v2 살색(윤기까지)을 알고, 옆과 뒤는 거기서 부드럽게 번져 가게 한다
            y = y * (1 - mv[:, None]) + c2 * mv[:, None]; LS = lgz & (v[:, 2] > -950) & ((cls(x) == 1) | sk | LS); z = np.where(LS)[0]; Az = A[z][:, z].tocsr(); dg = np.maximum(np.asarray(Az.sum(1)).ravel(), 1e-9); kn = (hit & (NR[s][:, 1] < -.35) & (q[:, 0] > .74) & (q[:, 1] > .47) & (q[:, 2] > .42))[z].astype(float)
            for _ in range(6): kn = np.minimum(kn, (Az @ kn) / dg)
            kn = kn > .8; col = q[z, :3].copy(); w_ = cKDTree(v[z][kn]).query(v[z][~kn], k=24, workers=8)[1]; col[~kn] = col[kn][w_].mean(1); sm = lambda c_: .5 * c_ + .5 * (Az @ c_) / dg[:, None]
            for _ in range(500): t_ = sm(col); t_[kn] = col[kn]; col = t_
            for _ in range(12): col = sm(col)
            bk = ss((v[z, 1] + 30) / 60)[:, None]; y[z] = col * (1 - bk * np.array([.03, .07, .06])); mv[z] = 0; g2[z] = 0; fv = g2; print('  다리 살: 아는 점', kn.sum(), '/', len(z))
        y = y * (1 - mv[:, None]) + c2 * mv[:, None]; fm = fm * (1 - mv); print(k, 'v2 그림을 옮긴 비율: 전체', (mv > .5).mean().round(2), '보이는 곳', (mv > .5)[vi > .15].mean().round(2))
    OUT[k] = dict(**({'lg': LS} if k == 'Body' else {}), tv=mv, fv=fv if k in GR else np.zeros(len(v)), r=r_[:, 3:6], v=M[k]['v'], f=M[k]['f'], c=np.clip(y, 0, 1) ** 2.2, vis=vi, front=front[s], ov=fm)
for k in K:
    if k not in M: m = K.index(k); s = slice(of[m], of[m + 1]); OUT[k] = dict(ALL[k], vis=vis[s], front=front[s])
pickle.dump(OUT, open('work/v3/hi.pkl', 'wb')); print(round(time.time() - t0, 1), {k: round(float(p['vis'].mean()), 2) for k, p in OUT.items() if k[:4] != 'Face'})
