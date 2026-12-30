"""앞, 왼쪽, 뒤 그림(왼쪽은 뒤집어 오른쪽에도)을 부품에 붙여 그림 파일(텍스처)로 굽는다.
인자: 부품이름 입력이름 [크기] [방향들: flb] . work/p/이름_{dense,low}.npz를 읽어 work/p/이름.npz(v,f,uv)와 이름.png를 만든다. 안 보이는 곳은 같은 재질(뽑은 색이 비슷하고 가까운 곳)의 그림 색을 가져온다."""
import sys, json, os, numpy as np; sys.path.insert(0, 'scripts')
from PIL import Image
from scipy import ndimage as N
from scipy.spatial import cKDTree
from camfit import fit, project
from flow import flow, splat
name, inp = sys.argv[1], sys.argv[2]; SZ = int(sys.argv[3]) if len(sys.argv) > 3 else 4096; VW = sys.argv[4] if len(sys.argv) > 4 else 'flb'; FOV = 20.
D = np.load(f'work/p/{name}_dense.npz'); v, n, c = D['v'], D['n'], D['c']; L = np.load(f'work/p/{name}_low.npz'); lv, lf, uv = L['v'].astype('f8'), L['f'], L['uv'].astype('f8')
ROT = dict(f=lambda x: x, l=lambda x: np.c_[x[:, 1], -x[:, 0], x[:, 2]], b=lambda x: np.c_[-x[:, 0], -x[:, 1], x[:, 2]], r=lambda x: np.c_[-x[:, 1], x[:, 0], x[:, 2]])
FN = dict(f='front', l='left', b='back', r='left'); GAIN = dict(f=1.6, l=.8, b=1.3, r=.8)
def lin(a): return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
HI = {}
BT = dict(body=dict(f=[(476, 265), (474, 292), (463, 315), (451, 347), (432, 390), (548, 266), (550, 293), (558, 319), (571, 349), (583, 391)], l=[(378, 255), (384, 282), (390, 311), (396, 343), (402, 388)], R=9.5), torso=dict(f=[(430, 707), (424, 770), (399, 826), (600, 708), (603, 771), (624, 828)], l=[(380, 678), (394, 742), (408, 808)], R=19.5)).get(inp, {})
def nobtn(I, k, z):
    """그림에서 앞단추를 지운다. 단추는 조립할 때 따로 만들어 단다"""
    a_ = np.asarray(I).astype('f4').copy(); k = 'l' if k == 'r' else k
    for x_, y_ in BT.get(k, []):
        x_, y_, R_ = x_ * z, y_ * z, BT['R'] * z; m = int(R_ * 1.6 + 6); X0, Y0 = int(x_) - m, int(y_) - m; q = a_[Y0:Y0 + 2 * m, X0:X0 + 2 * m]; yy, xx = np.mgrid[:2 * m, :2 * m]; d = np.hypot(xx + X0 - x_, yy + Y0 - y_); g = (d > R_) & (d < m) & (q.max(2) < 105) & (q.max(2) > 12); h = d <= R_
        if g.sum() < 20: continue
        dd, j = cKDTree(np.c_[xx[g], yy[g]]).query(np.c_[xx[h], yy[h]], k=min(24, int(g.sum()))); w = 1 / (dd + 1) ** 2; q[h] = (q[g][j] * w[..., None]).sum(1) / w.sum(1)[:, None]
    return Image.fromarray(a_.clip(0, 255).astype('u1'))
def samp(k, A, u, w):
    if HI[k] is None: return np.stack([N.map_coordinates(A[j], [w, u], order=1, mode='nearest') for j in range(3)], 1)
    return np.stack([N.map_coordinates(HI[k][j], [w * 2 + .5, u * 2 + .5], order=1, mode='nearest') for j in range(3)], 1)
HAIR = name[:4] == 'hair' or name[:3] == 'bun'; VF = np.load(f'work/p/{name}_fit.npy').astype('f8') if os.path.exists(f'work/p/{name}_fit.npy') else v
def hm(I):
    a_ = np.asarray(I).astype('f4') / 255; return N.binary_closing(N.binary_opening(((a_[..., 0] - a_[..., 2] > .1) & (a_.max(2) > .15)) | (a_.min(2) > .66), iterations=1), iterations=2) if HAIR else np.ones(a_.shape[:2], bool)
def views():
    cf = f'work/p/{name}_cam.json'; cams = json.load(open(cf)) if os.path.exists(cf) else {}
    for k in VW + ('r' if 'l' in VW else ''):
        p = f'work/in_{inp}_{FN[k]}.png' if len(VW) > 1 else f'work/in_{inp}.png'; I = nobtn(Image.open(p).convert('RGB'), k, 1)
        if k not in cams:
            if k == 'r': q = cams['l']; cams[k] = [q[0], q[1], -q[2], q[3]]
            else: q, io = fit(ROT[k](VF), p, FOV); cams[k] = [float(x) for x in q]; print(k, '겹침', round(float(io), 4), [round(float(x), 2) for x in q], flush=True)
        if k == 'r': I = I.transpose(Image.FLIP_LEFT_RIGHT)
        A = np.asarray(I).astype('f8') / 255; M = N.binary_erosion(N.binary_fill_holes(A.max(2) > .035), iterations=3) & N.binary_erosion(hm(I), iterations=2); i = N.distance_transform_edt(~M, return_distances=False, return_indices=True); A = np.stack([lin(A[i[0], i[1]])[..., j] for j in range(3)]); H_ = None; hf = f'work/hi_{inp}_{FN[k]}.png'
        if os.path.exists(hf):
            I2 = nobtn(Image.open(hf).convert('RGB'), k, 2); I2 = I2.transpose(Image.FLIP_LEFT_RIGHT) if k == 'r' else I2; H_ = lin(np.asarray(I2).astype('f4') / 255); M2 = np.kron(M, np.ones((2, 2), bool)); M2 = N.binary_erosion(M2, iterations=1) & hm(I2); i = N.distance_transform_edt(~M2, return_distances=False, return_indices=True); H_ = np.moveaxis(H_[i[0], i[1]], -1, 0).astype('f4')
        HI[k] = H_; yield k, cams[k], A, M
    json.dump(cams, open(cf, 'w'))
VS = list(views()); FL = {}; dbg = []; WARP = '--nowarp' not in sys.argv
if WARP:
    ff = f'work/p/{name}_flow.npz'; FL = dict(np.load(ff)) if os.path.exists(ff) else {}
    for k, cam, A, M in VS:
        if k in FL: continue
        X, Q = ROT[k](v), ROT[k](n); fq = D['f']; ad = lambda y: np.concatenate([y, y[fq].mean(1), *[y[fq[:, [i, (i + 1) % 3]]].mean(1) for i in range(3)]]); X, Q, c4 = ad(X), ad(Q), ad(c); u, w = project(X, cam, FOV); d = X - [0, -cam[0], 0]; r = np.linalg.norm(d, axis=1); fc = (Q * d).sum(1) < 0
        if k == 'r': FL['r'] = np.stack([FL['l'][0][:, ::-1], -FL['l'][1][:, ::-1]]); continue
        J = np.where(A <= .0031308, A * 12.92, 1.055 * np.maximum(A, 1e-9) ** (1 / 2.4) - .055).transpose(1, 2, 0) * M[..., None]; FL[k], (a_, j_) = flow(u[fc], w[fc], r[fc], np.clip(c4[fc], 0, 1) ** (1 / 2.2), J); print(k, '당긴 양(픽셀) 평균', np.hypot(*FL[k])[M[::2, ::2]].mean().round(1), '최대', np.hypot(*FL[k])[M[::2, ::2]].max().round(1), flush=True)
        yy, xx = np.mgrid[:512, :512]; jw = np.stack([N.map_coordinates(j_[..., i], [yy + FL[k][0] / 2, xx + FL[k][1] / 2], order=1) for i in range(3)], -1); dbg.append(np.vstack([(a_ + j_) / 2, (a_ + jw) / 2]))
    np.savez(ff, **FL)
    if dbg: Image.fromarray((np.hstack(dbg).clip(0, 1) * 255).astype('u1')).save(f'work/p/{name}_flow.png')
def warp(k, u, w):
    if k not in FL: return u, w
    q = [w / 2, u / 2]; return u + N.map_coordinates(FL[k][1], q, order=1, mode='nearest'), w + N.map_coordinates(FL[k][0], q, order=1, mode='nearest')
def look(k, cam, A, M, x, nn, zb=None):
    X, Q = ROT[k](x), ROT[k](nn); u, w = project(X, cam, FOV); d = X - [0, -cam[0], 0]; r = np.linalg.norm(d, axis=1); face = -(Q * d).sum(1) / r; G = 700; a, b = (w * G / 1024).astype(int).clip(0, G - 1), (u * G / 1024).astype(int).clip(0, G - 1)
    if zb is None: z = np.full((G, G), 9e9); np.minimum.at(z, (a, b), r); zb = (N.minimum_filter(z, 5), N.minimum_filter(z, 13))
    tl_ = TOL + (0 if HAIR else (.0012 if name[:4] == "body" else .0035) * np.clip(np.sqrt(np.maximum(1 - face ** 2, 0)) / np.maximum(face, .15), 0, 5)); vis = np.clip(1 - (r - zb[0][a, b] - tl_) / .009, 0, 1) * np.where(r - zb[1][a, b] > .035, .12, 1); u, w = warp(k, u, w); ins = N.map_coordinates(M.astype('f4'), [w, u], order=1); s = np.clip((face - .12) / .55, 0, 1); return u, w, s * s * (3 - 2 * s) * vis * ins, zb
ss = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1))
def klass(x):
    """색을 재질로 부드럽게 나눈다: 살, 금, 붉은 천, 자줏빛 천, 검은 천"""
    r, g, b = x.T; m = x.max(1) + 1e-6; y = ss(((g - b) / m - .19) / .1); sk = ss((r - .42) / .16) * ss((g / m - .46) / .12) * ss((b / m - .34) / .1) * (1 - y); go = ss((r - .2) / .15) * ss((g / m - .42) / .14) * y * (1 - sk); rd = ss((r - .1) / .16) * ss((.52 - g / m) / .14) * (1 - sk) * (1 - go); cr = rd * ss((b / m - .22) / .14); rd = rd - cr; K = np.stack([sk, go, rd, cr], 1); return np.c_[K, np.clip(1 - K.sum(1), 0, 1)]
def blobs(G):
    """작고 둥근 금색 덩어리(단추, 무늬)의 자리와 크기"""
    L_, n_ = N.label(G); o = []
    for i, sl in enumerate(N.find_objects(L_)):
        m = L_[sl] == i + 1; h, w = m.shape; a = m.sum()
        if 20 < a < 2600 and max(h, w) < 2.3 * min(h, w) + 3 and a > .42 * h * w: y, x = np.nonzero(m); o.append((y.mean() + sl[0].start, x.mean() + sl[1].start, a))
    return np.array(o).reshape(-1, 3)
def bfix():
    """단추처럼 작은 금 장식은 하나씩 짝지어 이동표를 고친다"""
    from flow import splat
    for k, cam, A, M in VS:
        if k == 'r': FL[k] = np.stack([FL['l'][0][:, ::-1], -FL['l'][1][:, ::-1]]); continue
        X, Q = ROT[k](v), ROT[k](n); u, w = project(X, cam, FOV); d = X - [0, -cam[0], 0]; r = np.linalg.norm(d, axis=1); fc = (Q * d).sum(1) < 0; im, m_ = splat(u[fc], w[fc], r[fc], np.clip(c[fc, :3], 0, 1) ** (1 / 2.2), 512); kg = lambda I: klass(I.reshape(-1, 3))[:, 1].reshape(I.shape[:2])
        ga = N.zoom(kg(im) * m_, 2, order=1) > .5; gb = kg(np.moveaxis(np.clip(A, 0, 1), 0, -1) ** (1 / 2.2)) * M > .5; gb = gb.astype('f4'); ga = N.gaussian_filter(ga.astype('f4'), .7); Bb = blobs(N.binary_opening(gb > .5, iterations=2)); W_ = np.zeros((512, 512)); S_ = np.zeros((2, 512, 512)); yy, xx = np.mgrid[:512, :512] * 2.; mv = []
        for by, bx, ar in Bb:
            R_ = np.sqrt(ar / np.pi); r_ = int(R_ * 1.5 + 5); oy, ox = np.mgrid[-r_:r_ + 1, -r_:r_ + 1]; ds = np.hypot(oy, ox) <= r_; oy, ox = oy[ds], ox[ds]; q = np.array([by, bx])
            for _ in range(8): q = np.array([by, bx]) - [float(N.map_coordinates(FL[k][i], [[q[0] / 2], [q[1] / 2]], order=1, mode='nearest')[0]) for i in (0, 1)]
            T_ = N.map_coordinates(gb, [by + oy, bx + ox], order=1); sy, sx = np.mgrid[-16:17, -16:17]; sy, sx = sy.ravel(), sx.ravel(); O_ = N.map_coordinates(ga, [(q[0] + sy)[:, None] + oy, (q[1] + sx)[:, None] + ox], order=1); sco = 1 - np.abs(O_ - T_).mean(1) - .0006 * np.hypot(sy, sx) ** 1.3; m_i = sco.argmax(); z0 = sco[(sy == 0) & (sx == 0)][0]
            if (O_[m_i] * T_).sum() < .45 * T_.sum() or sco[m_i] < .6: continue
            q2 = q + [sy[m_i], sx[m_i]]; e = np.array([by, bx]) - q2 - [float(N.map_coordinates(FL[k][i], [[q2[0] / 2], [q2[1] / 2]], order=1, mode='nearest')[0]) for i in (0, 1)]; g = np.exp(-(((yy - q2[0]) ** 2 + (xx - q2[1]) ** 2) / (2 * (R_ * 1.2 + 3) ** 2)) ** 1.5); W_ += g; S_ += g * e[:, None, None]; mv.append(np.hypot(*e))
        FL[k] = FL[k] + S_ / np.maximum(W_, 1); print(k, '맞춘 금 장식', len(mv), '/', len(Bb), '옮긴 픽셀', np.round(np.mean(mv), 1) if mv else 0)
    np.savez(f'work/p/{name}_flow2.npz', **FL)
if not HAIR and WARP: bfix()
elif WARP: np.savez(f'work/p/{name}_flow2.npz', **FL)
TOL = .006 if HAIR else .011
ZB = {}; TT = {}; SS = {}
NS0 = None
F0_ = D['f']; E0_ = np.r_[F0_[:, [0, 1]], F0_[:, [1, 2]], F0_[:, [2, 0]]]; dg0 = np.maximum(np.bincount(E0_.ravel(), minlength=len(v)), 1); ns0 = n.astype(float).copy()
for _ in range(8): o_ = np.zeros_like(ns0); np.add.at(o_, E0_[:, 0], ns0[E0_[:, 1]]); np.add.at(o_, E0_[:, 1], ns0[E0_[:, 0]]); ns0 = ns0 * .4 + .6 * o_ / dg0[:, None]
ns0 /= np.maximum(np.linalg.norm(ns0, axis=1, keepdims=True), 1e-9); ns0 = np.where(((ns0 * n).sum(1) > .2)[:, None], ns0, n)
for k, cam, A, M in VS: u, w, SS[k], ZB[k] = look(k, cam, A, M, v, ns0); TT[k] = samp(k, A, u, w)
sc = np.ptp(v, 0).max() / 2; cs = np.clip(c, 0, 1) ** (1 / 2.2); gm = lambda x: np.clip(x, 0, 1) ** (1 / 2.2); ss = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1)); main = [k for k in 'fb' if k in SS]
F_ = D['f']; ED = np.r_[F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]]; DG = np.maximum(np.bincount(ED.ravel(), minlength=len(v)), 1).astype(float)
def avg(x):
    o = np.zeros_like(x); np.add.at(o, ED[:, 0], x[ED[:, 1]]); np.add.at(o, ED[:, 1], x[ED[:, 0]]); return (o.T / DG).T
BOOT = name[:4] == 'body'
def boot(): return (np.abs(v[:, 0] - .0087) < .082) & (v[:, 2] < -.235) & (v[:, 1] < .05)
def cuff(): return (np.abs(v[:, 0]) > .17) & (v[:, 2] > .07) & (v[:, 2] < .2) if name[:4] == 'body' else np.zeros(len(v), bool)
def nogold(cs):
    """그림에 금이 없는 자리에 뽑힌 금색은 옆 천 색으로 바꾼다(장화 끈 둘레, 코트 옆 가장자리)"""
    al = np.zeros(len(v)); BODY = name[:4] == 'body'; mx_ = np.max(list(SS.values()), 0); CUF = cuff(); BTN = (np.abs(v[:, 0]) < .1) & (v[:, 1] < 0) & ((v[:, 2] > -.05) if BODY else (v[:, 2] < -.12))
    if not BODY: x_ = (v[:, 0] - .006) * 422.5; hr = (np.abs(x_) < 38) & (v[:, 2] > .2) & (v[:, 1] < .05) & (klass(cs[:, :3])[:, 0] > .15); cs = cs.copy(); cs[hr, :3] = [.09, .06, .07]; print('장미 뒤 살색을 검은 천으로', hr.sum())
    kg = klass(cs[:, :3])[:, 1]
    for k, cam, A, M in VS:
        if k not in 'fb' and not BODY: continue
        g = klass(np.clip(A, 0, 1).reshape(3, -1).T ** (1 / 2.2))[:, 1].reshape(A.shape[1:]) * M > .4; g = N.binary_opening(g, iterations=1); dt = N.distance_transform_edt(~g); u, w = project(ROT[k](v), cam, FOV); u, w = warp(k, u, w); d = N.map_coordinates(dt, [w, u], order=1, mode='nearest'); f_ = np.clip((ROT[k](ns0) * [0, -1, 0]).sum(1) * 4 + 1, 0, 1); mg = np.where(BTN, 3.5, 13 - (9.5 if BODY else 5) * ss((SS[k] - .02) / .1)); al0 = ss((mg - d) / np.minimum(mg * .5, 6)) * f_
        if k in 'fb': al = np.where(CUF, al, np.maximum(al, al0))
        al = np.where(CUF & (SS[k] >= mx_ - 1e-9), ss((4.5 - d) / 2.5), al)
    bad = (kg > .12) & (al < .5); ok = np.where(kg < .05)[0]; d, j = cKDTree(np.c_[v[ok]]).query(v[bad], k=12, workers=3); o = cs.copy(); wt = 1 / (d + 1e-3); o[bad, :3] = (cs[ok][j][..., :3] * wt[..., None]).sum(1) / wt.sum(1)[:, None]; bt = np.zeros(len(v), bool)
    if BOOT: bt = bad & boot(); o[bt, :3] = [.54, .02, .08]
    print('지운 금색 점', bad.sum(), '장화 끈', bt.sum(), '남은 금색 점', ((kg > .3) & ~bad).sum()); return o
def lut(own, tgt, w):
    """머리카락용: 뽑은 색이 비슷한 곳들이 그림에서 띤 색의 평균"""
    global RC; RC = {}; g = np.where(w > .5)[0]; g = np.random.default_rng(0).choice(g, min(len(g), 80000), False); q = np.round(own * 40).astype(int); u_, iv = np.unique(q, axis=0, return_inverse=True); d, j = cKDTree(own[g]).query(u_ / 40., k=200, workers=3); wt = np.exp(-(d / .06) ** 2) + 1e-4; t = tgt[g][j]; m = (t * wt[..., None]).sum(1) / wt.sum(1)[:, None]; kd = cKDTree(u_ / 40.); d, j = kd.query(own, k=min(8, len(u_)), workers=3); wt = np.exp(-(d / .025) ** 2) + 1e-9; return (m[j] * wt[..., None]).sum(1) / wt.sum(1)[:, None]
def ramp(own, tgt, w, nb=24):
    """재질마다 뽑은 색의 밝기를 그림의 밝기 분포에 맞추고, 그 밝기에서 그림이 실제로 쓴 색을 가져온다"""
    LW = np.array([.35, .5, .15]); ka, kb = klass(own), klass(tgt); la, lb = own @ LW, tgt @ LW; out = np.zeros_like(own); tot = np.zeros(len(own)); global RC; RC = {}; qs = np.linspace(.01, .99, nb)
    for j, nm in enumerate(('살', '금', '빨강', '자주', '검정')):
        i = np.where((w > .5) & (ka[:, j] > .6) & (kb[:, j] > .6))[0]
        if len(i) < 60: continue
        qa, qb = np.quantile(la[i], qs), np.quantile(lb[i], qs); qa = qa + np.arange(nb) * 1e-6; h = max((qb[-1] - qb[0]) / 14, .012); t = np.stack([(tgt[i] * (g := np.exp(-((lb[i] - q) / h) ** 2))[:, None]).sum(0) / g.sum() for q in qb]); c_ = np.stack([np.interp(la, qa, t[:, d]) for d in range(3)], 1); out += c_ * ka[:, j:j + 1]; tot += ka[:, j]; RC[j] = c_; print('  ', nm, len(i), '뽑은 색', own[i].mean(0).round(2), '그림 색', tgt[i].mean(0).round(2))
    r = np.clip(1 - tot, 0, 1)[:, None]; return (out + own * r).clip(0, 1)
def lo_(x, it):
    for _ in range(it): y = x.copy(); np.minimum.at(y, ED[:, 0], x[ED[:, 1]]); np.minimum.at(y, ED[:, 1], x[ED[:, 0]]); x = y
    return x
def sm(x, it):
    for _ in range(it): x = avg(x)
    return x
bs = np.max([SS[k] for k in main], 0); cc = np.where((SS['f'] >= SS.get('b', SS['f'] * 0))[:, None], TT['f'], TT.get('b', TT['f'])); cs = nogold(cs) if name[:4] in ('body', 'tors') else cs; own = cs[:, :3]; r0 = bs > .7; EXr = EXg = (lut if HAIR else ramp)(own, gm(cc), ss((bs - .45) / .3)); ka = klass(own); gi = np.where(r0 & (np.linalg.norm(EXg - gm(cc), axis=1) < .25))[0]; gi = np.random.default_rng(1).choice(gi, min(len(gi), 60000), False); d_, j_ = cKDTree(np.c_[v[gi] / sc, ka[gi] * .5]).query(np.c_[v / sc, ka * .5], k=60, workers=3); wt = np.exp(-(d_ / .05) ** 2); EXg = (EXg + ((gm(cc) - EXg)[gi][j_] * wt[..., None]).sum(1) / (wt.sum(1) + 6)[:, None]).clip(0, 1); 
IT = 5 if len(v) > 150000 else 4; KS, RS = [], []
for j in RC: k_ = ka[:, j:j + 1]; q_ = sm(k_, IT); KS.append(q_[:, 0]); num = (RC[j] + (EXg - EXr)) * k_; RS.append(np.where(k_ > .85, RC[j] + (EXg - EXr), sm(num, IT + 5) / np.maximum(sm(k_, IT + 5), 1e-6)))
if 1 in RC:  # 금은 얼룩과 초록 기를 없앤다
    i_ = list(RC).index(1); g_k = ka[:, 1:2]; q_ = sm(RS[i_] * g_k, 9) / np.maximum(sm(g_k, 9), 1e-6); q_ = q_ * .75 + RS[i_] * .25; q_[:, 0] = np.maximum(q_[:, 0], .5); q_[:, 1] = np.clip(q_[:, 1], q_[:, 0] * .58, q_[:, 0] * .8); q_[:, 2] = np.minimum(q_[:, 2], q_[:, 0] * .5); RS[i_] = q_
KS = np.stack(KS, 1) if RC else np.zeros((len(v), 1)); RS = np.stack(RS, 1).clip(0, 1) if RC else np.zeros((len(v), 1, 3)); has = np.stack([ka[:, j] for j in RC], 1).sum(1) if RC else np.zeros(len(v))
def mix(K, C_, own_, h):
    if not RC: return own_ ** 2.2
    K = np.maximum(K, 0); cl = [i for i, j in enumerate(RC) if j >= 2]; tp = [i for i, j in enumerate(RC) if j < 2]; cs_ = K[:, cl].sum(1); q = K[:, cl] ** 2; q = q / np.maximum(q.sum(1, keepdims=True), 1e-9); G_ = np.c_[K[:, tp], cs_] ** 5; G_ = G_ / np.maximum(G_.sum(1, keepdims=True), 1e-9); K = np.empty_like(K); K[:, tp] = G_[:, :-1]; K[:, cl] = q * G_[:, -1:]; x = (C_ * K[..., None]).sum(1); h = ss((h - .3) / .4)[:, None]; return (x * h + own_ * (1 - h)) ** 2.2
EX = mix(KS, RS, EXg, sm(has, 3)); hs = sm(has, 3); print('색 바꾸기 오차(0-1)', np.abs(EXg - gm(cc))[r0].mean().round(4), '바꾸기 전', np.abs(own - gm(cc))[r0].mean().round(4))
CON = {}
for k in SS:
    e = np.linalg.norm(gm(TT[k]) - EXg, axis=1); q = (SS[k] > .05).astype(float); e = e * q
    for _ in range(8): e = avg(e); q = avg(q)
    e = np.exp(-(e / np.maximum(q, .05) / ((.2 if name[:4] == 'body' else .14) if k in 'lr' else .24)) ** 2); CON[k] = e * ss((SS[k] - .2) / .3) if k in 'lr' else e + (1 - e) * ss((SS[k] - .22) / .2)
WV = {k: sm(lo_(SS[k], 1), 2) * CON[k] for k in SS}; cloth = np.clip(ka[:, 2:].sum(1), 0, 1) if not HAIR else np.ones(len(v)); BD = name[:4] == 'body'
if BD:
    for k in 'lr': WV[k] = WV[k] * (1 - .97 * sm(cloth, 2))  # 옆 그림의 치마는 앞뒤 그림과 색이 달라서 안 쓴다
CF_ = sm(cuff().astype(float), 3) if BD else 0
if BD:
    for k in 'lr': WV[k] = WV[k] * (1 - CF_) + sm(lo_(SS[k], 1), 2) * CF_
best = np.max(list(WV.values()), 0); W = np.zeros(len(v)); CC = np.zeros((len(v), 3))
for k in SS: s6 = WV[k] ** 4 * GAIN[k]; CC += TT[k] * s6[:, None]; W += s6
CC /= np.maximum(W, 1e-12)[:, None]
# 안 보이는 천은 보이는 곳의 색을 겉면을 따라 부드럽게 이어 준다. 뽑은 색이 다른 천으로는 안 넘어간다
import scipy.sparse as sp; from scipy.sparse.linalg import cg
cl0 = cloth
if BD: cloth = np.clip(1 - ka[:, 1], 0, 1)
ew = np.exp(-(np.linalg.norm(own[ED[:, 0]] - own[ED[:, 1]], axis=1) / .07) ** 2) * np.minimum(cloth[ED[:, 0]], cloth[ED[:, 1]]) + 1e-5; n_ = len(v); A_ = sp.coo_matrix((ew, (ED[:, 0], ED[:, 1])), (n_, n_)).tocsr(); A_ = A_ + A_.T; fixw = 20. * ss((best - .3) / .25) * cloth; reg = 2e-4 if not HAIR else 4e-3; BB = boot() & (((gm(CC).max(1) > .23) & (ka[:, 4] > .4)) | (np.ptp(gm(CC), 1) > .16)) & (ka[:, 2] < .4) if BD else np.zeros(n_, bool); fixw = np.where(BB, 0, fixw); gf = np.where((best > .45) & (cloth > .6) & ~BB)[0]; lf_ = np.where((best < .42) & (cloth > .3))[0]; dn_, jn_ = cKDTree(v[gf]).query(v[lf_], k=6, workers=3); okn = (dn_ < (.018 if name[:4] == 'body' else .006) * sc * 2) & ((ns0[gf][jn_] * ns0[lf_][:, None]).sum(2) > .45); hit = okn.any(1); wn = okn / (dn_ + 5e-4); CC[lf_[hit]] = ((CC[gf][jn_] * wn[..., None]).sum(1) / np.maximum(wn.sum(1), 1e-9)[:, None])[hit]; fixw[lf_[hit]] = 8.; Q_ = sp.diags(np.asarray(A_.sum(1)).ravel() + fixw + reg) - A_; Mi = sp.diags(1 / Q_.diagonal()); g_ = gm(CC); HM = np.stack([cg(Q_, fixw * gm(CC)[:, j] + reg * EXg[:, j], x0=np.where(best > .3, g_[:, j], EXg[:, j]), rtol=1e-4, maxiter=700, M=Mi)[0] for j in range(3)], 1).clip(0, 1); lu = EXg.mean(1); HM = (HM * np.clip((lu + .08) / (sm(lu, 25) + .08), .86, 1.16)[:, None]).clip(0, 1)
for i, j in enumerate(RC):
    if j >= 2 or (BD and j == 0): RS[:, i] = np.where(cloth[:, None] > .6, HM, sm(HM * cloth[:, None], 8) / np.maximum(sm(cloth, 8), 1e-6)[:, None])
EXg = np.where(cloth[:, None] > .6, HM, EXg); EX = mix(KS, RS, EXg, hs)
vs_ = sm(v, 14); ns_ = sm(n, 6); ns_ /= np.maximum(np.linalg.norm(ns_, axis=1, keepdims=True), 1e-9); cv = ((v - vs_) * ns_).sum(1); cv = sm(cv, 2); sg = np.quantile(np.abs(cv), .8) + 1e-9; tv_ = np.tanh(cv / sg); gd = ka[:, 1] if not HAIR else 0
amp = .17 if HAIR else .07 + .22 * gd; SHD = np.where(tv_ > 0, 1 + tv_ * amp * .5, 1 + tv_ * amp)[:, None] ** (np.array([.45, 1.1, 1.6]) if HAIR else np.array([.75, 1.05, 1.3])); EXg = (EXg * SHD).clip(0, 1); RS = (RS * SHD[:, None]).clip(0, 1); EX = mix(KS, RS, EXg, hs)
b_ = ss((best - .16) / .24)[:, None]; full = EX * (1 - b_) + CC * b_; print('그림 색을 바로 받은 점', (best > .45).mean().round(3))
np.savez(f'work/p/{name}_col.npz', ex=EX, col=full, best=best)
# --- 굽기: UV 삼각형마다 픽셀 자리의 3D 점을 구한다
P = uv.copy(); P[..., 0] *= SZ; P[..., 1] = (1 - P[..., 1]) * SZ; T = np.full((SZ, SZ), -1, 'i4'); lo = np.floor(P.min(1) - .5).astype(int).clip(0, SZ - 1); hi = np.ceil(P.max(1) + .5).astype(int).clip(0, SZ - 1); px, py, pt, b1, b2 = [], [], [], [], []
a, b, e = P[:, 0], P[:, 1], P[:, 2]; det = (b[:, 0] - a[:, 0]) * (e[:, 1] - a[:, 1]) - (e[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]); wh = hi - lo + 1; key = np.maximum(wh[:, 0], wh[:, 1]); 
for lim0, lim in ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 4096)):
    ids = np.where((key > lim0) & (key <= lim) & (np.abs(det) > 1e-9))[0]
    if not len(ids): continue
    m = int(key[ids].max()); gy, gx = np.mgrid[:m, :m]; gx, gy = gx.ravel(), gy.ravel(); ch = max(1, int(3e6 // (m * m)))
    for z in range(0, len(ids), ch):
        q = ids[z:z + ch]; X = lo[q, 0][:, None] + gx; Y = lo[q, 1][:, None] + gy; fx, fy = X + .5 - a[q, 0][:, None], Y + .5 - a[q, 1][:, None]; dt = det[q][:, None]; s = (fx * (e[q, 1] - a[q, 1])[:, None] - fy * (e[q, 0] - a[q, 0])[:, None]) / dt; t = (fy * (b[q, 0] - a[q, 0])[:, None] - fx * (b[q, 1] - a[q, 1])[:, None]) / dt; ok = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6) & (X < SZ) & (Y < SZ); r, cc = np.where(ok); px.append(X[r, cc]); py.append(Y[r, cc]); pt.append(q[r]); b1.append(s[r, cc]); b2.append(t[r, cc])
px, py, pt, b1, b2 = map(np.concatenate, (px, py, pt, b1, b2)); print('픽셀', len(px), round(len(px) / SZ ** 2, 3), flush=True)
fn = np.cross(lv[lf[:, 1]] - lv[lf[:, 0]], lv[lf[:, 2]] - lv[lf[:, 0]]); ln = np.zeros_like(lv)
for i in range(3): np.add.at(ln, lf[:, i], fn)
ln /= np.maximum(np.linalg.norm(ln, axis=1, keepdims=True), 1e-12); KD = cKDTree(v);  OUT = np.zeros((SZ, SZ, 3), 'f4'); cov = np.zeros((SZ, SZ), bool)
for z in range(0, len(px), 1500000):
    s = slice(z, z + 1500000); f_ = lf[pt[s]]; B = np.c_[1 - b1[s] - b2[s], b1[s], b2[s]]; x = np.einsum('ij,ijk->ik', B, lv[f_]); nn = np.einsum('ij,ijk->ik', B, ln[f_]); nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9); W = np.zeros(len(x)); C = np.zeros((len(x), 3)); bs = np.zeros(len(x)); kd_, kj = KD.query(x, k=4, workers=3); wt = 1 / (kd_ + 2e-4) ** 2; wt /= wt.sum(1)[:, None]; F = mix((KS[kj] * wt[..., None]).sum(1), (RS[kj] * wt[..., None, None]).sum(1), (EXg[kj] * wt[..., None]).sum(1), (hs[kj] * wt).sum(1))
    for k, cam, A, M in VS:
        q = (WV[k][kj] * wt).sum(1); i = np.where(q > .02)[0]; u, w = project(ROT[k](x[i]), cam, FOV); u, w = warp(k, u, w); t = samp(k, A, u, w); q4 = q[i] ** 4 * GAIN[k]; C[i] += t * q4[:, None]; W[i] += q4; bs = np.maximum(bs, q)
    C /= np.maximum(W, 1e-14)[:, None]; b_ = ss((bs - .16) / .24)[:, None]; C = F * (1 - b_) + C * b_; OUT[py[s], px[s]] = C; cov[py[s], px[s]] = True
i = N.distance_transform_edt(~cov, return_distances=False, return_indices=True); OUT = OUT[i[0], i[1]]; O = np.where(OUT <= .0031308, OUT * 12.92, 1.055 * np.maximum(OUT, 1e-9) ** (1 / 2.4) - .055); Image.fromarray((O.clip(0, 1) * 255).round().astype('u1')).save(f'work/p/{name}.png', compress_level=3); np.savez(f'work/p/{name}.npz', v=lv, f=lf, uv=uv); np.savez(f'work/p/{name}_px.npz', px=px.astype('i2'), py=py.astype('i2'), pt=pt.astype('i4'), b1=b1.astype('f4'), b2=b2.astype('f4')); print('끝', name)
