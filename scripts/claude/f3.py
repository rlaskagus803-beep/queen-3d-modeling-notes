"""3단계: 눈알, 속눈썹, 눈썹, 쌍꺼풀 선, 입 선, 입 안을 따로 만들고 깜빡임과 입 벌리기 모양을 만든다. 결과 work/face3.npz, work/iris.png"""
import sys, pickle; sys.path.insert(0, 'scripts')
from facelib import *
from scipy.interpolate import RectBivariateSpline as RB
from scipy.spatial import Delaunay, cKDTree
from scipy import ndimage as N
from PIL import ImageDraw
d = np.load('work/depth.npz'); G = {k: RB(d['gx'], d['gy'], d[k], s=2e-5) for k in 'RL'}; GM = RB(d['mx'], d['my'], d['M'], s=1e-6); q = np.load('work/face2.npz'); V, F, C, T, NV = q['V'], q['F'], q['C'], q['T'], q['N']
cr2 = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
OUT = 905.; lin = lambda s: 255 * np.where(np.asarray(s) <= 0, 0, 1)
def srgb(c): c = np.asarray(c, float) / 255; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def sy(k, p):
    """오른눈 좌표 p에서 살 깊이. 눈꼬리 바깥은 살을 따라 뒤로 돌지 않고 곧게 뻗는다"""
    x = p[:, 0]; a = G[k].ev(np.minimum(x, OUT), p[:, 1]); e = np.clip(x - OUT, 0, None); return np.minimum(G[k].ev(np.minimum(x, 975), p[:, 1]), a + e * S / K * 1.02) if e.any() else a
def put(k, p, off): y = sy(k, p) + off; return ray(p if k == 'R' else mir(p), y)
I = np.asarray(Image.open('part/head/out_front.png').convert('RGB')).astype('f8')
def pmask(P, er):
    im = Image.new('L', (1254 * 2, 1254 * 2)); ImageDraw.Draw(im).polygon([(x * 2, y * 2) for x, y in P], fill=255); m = np.asarray(im)[::2, ::2] > 0; e = N.binary_erosion(m, iterations=er); return e if e.sum() > 60 else m
def pick(P, pts, er=3):
    """부품 안쪽 색만 골라 가장자리까지 채운 색"""
    e = pmask(P, er); i = N.distance_transform_edt(~e, return_distances=False, return_indices=True); A = N.gaussian_filter(np.where(e[..., None], I, 0), (1, 1, 0)); B = N.gaussian_filter(e.astype(float), 1)[..., None]; A = (A / np.maximum(B, 1e-3))[i[0], i[1]]; A = N.gaussian_filter(A, (1.5, 1.5, 0)); return srgb(np.stack([N.map_coordinates(A[..., c], [pts[:, 1], pts[:, 0]], order=1) for c in range(3)], 1))
def solid(k, P, off, thick, wide, grid=4., back=.0015, col=None, er=3):
    """외곽선 P를 두께가 있는 덩어리로. 가운데로 갈수록 앞으로 볼록하다"""
    a, b = np.meshgrid(np.arange(P[:, 0].min(), P[:, 0].max(), grid), np.arange(P[:, 1].min(), P[:, 1].max(), grid)); a[1::2] += grid / 2; g = np.c_[a.ravel(), b.ravel()]; Pd = np.concatenate([P, (P + np.roll(P, -1, 0)) / 2]); t = cKDTree(Pd); g = g[inside(P, g) & (t.query(g)[0] > grid * .45)]; X = np.r_[P, g]; D_ = Delaunay(X).simplices; m = X[D_].mean(1); D_ = D_[inside(P, m)]; ar = cr2(X[D_[:, 1]] - X[D_[:, 0]], X[D_[:, 2]] - X[D_[:, 0]]); D_ = D_[np.abs(ar) > .02]; ar = ar[np.abs(ar) > .02]; D_[ar > 0] = D_[ar > 0][:, ::-1]
    h = np.clip(t.query(X)[0] / wide, 0, 1); h = np.sqrt(1 - (1 - h) ** 2); n = len(X); np_ = len(P); fr, bk = -off - thick * h, np.full(np_, back); Q = np.r_[X, P]; o = np.r_[fr, bk]; W = [[i, (i + 1) % np_, n + (i + 1) % np_] for i in range(np_)] + [[i, n + (i + 1) % np_, n + i] for i in range(np_)]; W = np.array(W)
    if cr2(np.roll(P, -1, 0), P).sum() > 0: W = W[:, ::-1]
    c = pick(P, Q, er) if col is None else np.tile(srgb(col), (len(Q), 1)); return Q, o, np.r_[D_, W], c
_u = spline(EYE_UP, 2); ss_ = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1))
# --- 홍채 그림
IC0 = (791., 525.); w, h = 55 * 1.04, 67 * 1.04; W, H = 512, 624; yy, xx = np.mgrid[:H, :W]; X = IC0[0] + ((xx + .5) / W * 2 - 1) * w; Y = IC0[1] + ((yy + .5) / H * 2 - 1) * h; im = np.stack([N.map_coordinates(I[..., c], [Y, X], order=3) for c in range(3)], -1); R_ = np.hypot((X - IC0[0]) / 55, (Y - IC0[1]) / 67)
kn = (R_ < .93) & (Y > np.interp(X, _u[:, 0], _u[:, 1]) + 5) & (Y < 583) & (np.hypot(X - 806.5, Y - 518) > 13.5); fill = None; wt = kn.astype(float)
for s in (160, 80, 40, 20, 10, 5): a = np.stack([N.gaussian_filter(im[..., c] * wt, s) for c in range(3)], -1); b = N.gaussian_filter(wt, s)[..., None]; e = a / np.maximum(b, 1e-6); t = np.clip(b * 2.5, 0, 1); fill = e if fill is None else fill * (1 - t) + e * t
sm = N.gaussian_filter(N.binary_erosion(kn, iterations=6).astype(float), 5)[..., None]; im = im * sm + fill * (1 - sm); top = ss_((512 - Y) / 45)[..., None]; im = im * (1 - top * .8) + np.array([48, 10, 8]) * top * .8; ring = ss_((R_ - .84) / .13)[..., None]; im = im * (1 - ring * .75) + np.array([84, 26, 12]) * ring * .75; bl = N.gaussian_filter(im, (2, 2, 0)); im = im + (im - bl) * .7
pu = np.hypot((X - 789) / 13, (Y - 531) / 17); t = ss_((1.12 - pu) / .24)[..., None]; im = im * (1 - t * .7) + np.array([104, 28, 6]) * t * .7; IRI = im.clip(0, 255); Image.fromarray(im.clip(0, 255).astype('u1')).save('work/iris.png')

PARTS = {}
def add(name, v, f, c, keys=None, uv=None, flip=False, mat='col'): PARTS[name] = dict(v=v, f=(f[:, ::-1] if flip else f), c=c, keys=keys or {}, uv=uv, mat=mat)
# --- 깜빡임
up = spline(EYE_UP, 2); lo = spline(EYE_LO, 2)[::-1]; w = np.sin(np.pi * np.linspace(0, 1, len(up))) ** .6; up2 = up - np.c_[0 * w, 5 * w]; o1 = np.argsort(lo[:, 0]); XL, XR = 703., 893.
yu = lambda x: np.interp(x, up2[:, 0], up2[:, 1]); yU = lambda x: np.interp(x, up[:, 0], up[:, 1])
_lx = np.linspace(XL, XR, 80); _ly = np.array([max([y for (x0, y0), (x1, y1) in zip(lo[:-1], lo[1:]) for y in ([y0 + (y1 - y0) * (x - x0) / (x1 - x0)] if x0 != x1 and min(x0, x1) <= x <= max(x0, x1) else [])] or [553 - 15 * (x - XL) / 190]) for x in _lx]); _ly[0], _ly[-1] = 553, 538; yl = lambda x: np.interp(x, _lx, _ly)
ch = lambda x: 553 - 15 * (np.clip(x, XL, XR) - XL) / 190; yc = lambda x: ch(x) + .74 * (yl(x) - ch(x))
ss = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1))
def lidmove(p):
    """살 점의 새 그림 자리(오른눈 좌표)"""
    x, y = p[:, 0], p[:, 1]; xc = np.clip(x, XL, XR); a, b, c = yu(xc), yl(xc), yc(xc); mid = (a + b) / 2; edge = ss(1 - np.maximum(XL - x, x - XR) / 14); dyu = (c - a + 1.5) * ss(1 - (a - y) / 78); dyl = (c - b - 1.5) * ss(1 - (y - b) / 40); return np.c_[x, y + np.where(y < mid, dyu, dyl) * edge]
def lashmove(p):
    x, y = p[:, 0], p[:, 1]; xc = np.clip(x, XL, XR); a = yU(xc); low = (y > a + 7) & (x > 830); c = yc(xc); out_ = np.clip(x - XR, 0, None); dy_up = c + (y - a) * (.62 - .1 * ss((x - 850) / 60)) - y; dy_up = dy_up * (x <= XR) + (yc(XR) - yU(XR) + (y - 537) * -.35 + out_ * .16) * (x > XR); bl = ss((x - 868) / 30); dy_up = dy_up * (1 - bl) + bl * ((yc(XR) - yU(XR)) + (y - 530) * -.35 + out_ * .16); dy_lo = (yc(xc) - yl(xc)) * .8 * (x <= XR); return np.c_[x, y + np.where(low, dy_lo, dy_up)]
pV = v2d(V); KEYS = {}; fr = (V[:, 1] < -.03)
for k, nm in (('R', 'blink_L'), ('L', 'blink_R')):  # 화면 오른쪽이 캐릭터의 왼눈
    pr = pV if k == 'R' else mir(pV); m = np.where(fr & (pr[:, 0] > 680) & (pr[:, 0] < 912) & (pr[:, 1] > 385) & (pr[:, 1] < 640))[0]; q0 = pr[m]; q1 = lidmove(q0); mv = np.abs(q1[:, 1] - q0[:, 1]); y0 = G[k].ev(q0[:, 0], q0[:, 1]); y1 = G[k].ev(q1[:, 0], q1[:, 1]); amt = ss(mv / 25); ny = V[m, 1] - y0 + y1 - .0035 * amt; X = V.copy(); r_ = ray(q1 if k == 'R' else mir(q1), ny); X[m] = np.where((mv > 1e-3)[:, None], r_, V[m]); KEYS[nm] = X
    # 속눈썹
    P = poly(LASH, 3.); Q, o, f, c = solid(k, P, .0035, .0075, 9., 4.5, .0005); c *= .92
    base = put(k, Q, o); Q2 = lashmove(Q); shut = put(k, Q2, o * .9 - .003); add('Lash_' + nm[-1], base, f, c, {nm: shut}, flip=k == 'L')
    tv, tf, tc = [], [], []; b0 = 0; t2 = []
    for t in TINY: q_, o, f, c = solid(k, spline([*t, t[0]], 1.5)[:-1], .0012, .0018, 2., 3., .0002, col=(150, 45, 40)); tv.append(put(k, q_, o)); t2.append(put(k, q_ + np.c_[0 * q_[:, 0], (yc(np.clip(q_[:, 0], XL, XR)) - yl(np.clip(q_[:, 0], XL, XR))) * .55], o)); tf.append(f + b0); tc.append(c); b0 += len(q_)
    add('LashLow_' + nm[-1], np.concatenate(tv), np.concatenate(tf), np.concatenate(tc), {nm: np.concatenate(t2)}, flip=k == 'L')
    P = poly(BROW, 3.5); Q, o, f, c = solid(k, P, .0014, .0045, 8., 5., .0006, er=4); add('Brow_' + nm[-1], put(k, Q, o), f, c, {'brow_up_' + nm[-1]: put(k, Q - [0, 14], o), 'brow_down_' + nm[-1]: put(k, Q + np.c_[0 * Q[:, 0], 12 * ss((820 - Q[:, 0]) / 130) + 3], o)}, flip=k == 'L')
    # 쌍꺼풀 선
    cr = spline(CREASE, 3); tg = np.gradient(cr, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); nr = np.c_[-tg[:, 1], tg[:, 0]]; wd = (1.5 * np.sin(np.pi * np.linspace(.04, .96, len(cr))) ** .7)[:, None]; P = np.r_[cr + nr * wd, (cr - nr * wd)[::-1]]; Q, o, f, c = solid(k, P, .0009, .0004, 1.5, 6., .0004, col=(228, 128, 112)); q2 = lidmove(Q); add('Crease_' + nm[-1], put(k, Q, o), f, c, {nm: put(k, q2, o - .0035)}, flip=k == 'L')
    # 눈알: 오목한 홍채 접시와 흰자
    IC, IA, IB = np.array([785., 525.]), 55., 67.; BACK, DISH = .0070, .0120; SG = 64; SG = 96; rr = list(np.linspace(0, 1, 27)[1:]); P = [IC]; o = [BACK + DISH]; f = []
    for r in rr:
        for j in range(SG): a = 2 * np.pi * j / SG; P.append(IC + [IA * r * np.cos(a), IB * r * np.sin(a)]); o.append(BACK + DISH * (1 - r ** 2.2))
    for j in range(SG): f.append([0, 1 + j, 1 + (j + 1) % SG])
    for i in range(len(rr) - 1):
        for j in range(SG): a, b = 1 + i * SG + j, 1 + i * SG + (j + 1) % SG; f += [[a, a + SG, b + SG], [a, b + SG, b]]
    P = np.array(P); u = (P - IC) / [IA, IB] * .5 / 1.04 + .5; u[:, 1] = 1 - u[:, 1]
    if k == 'L': u[:, 0] = 1 - u[:, 0]
    soft = lambda k, p: G[k].ev(np.clip(p[:, 0], 690, 905), np.clip(p[:, 1], 470, 600))
    pt = lambda p, o: ray(p if k == 'R' else mir(p), soft(k, p) + o); dx = {'look_right': (13, 0), 'look_left': (-13, 0), 'look_up': (0, -9), 'look_down': (0, 9)}; sg = 1 if k == 'R' else -1
    keyf = lambda p, o: {n: pt(p + [a * sg, b], np.asarray(o)) for n, (a, b) in dx.items()}
    add('Iris_' + nm[-1], pt(P, np.array(o)), np.array(f)[:, ::-1], srgb(np.stack([N.map_coordinates(IRI[..., c], [(1 - u[:, 1]) * H - .5, u[:, 0] * W - .5], order=1, mode='nearest') for c in range(3)], 1)), keyf(P, o), flip=k == 'L')
    P, o, f = [], [], []; SG = 64; rr = [.985, 1.15, 1.35, 1.6, 1.9, 2.25]
    for r in rr:
        for j in range(SG): a = 2 * np.pi * j / SG; P.append(IC + [IA * r * np.cos(a), IB * (1 + (r - 1) * .42) * np.sin(a)]); o.append(BACK + .001 + .003 * (r - .985))
    for i in range(len(rr) - 1):
        for j in range(SG): a, b = i * SG + j, i * SG + (j + 1) % SG; f += [[a, a + SG, b + SG], [a, b + SG, b]]
    P = np.array(P); xc = np.clip(P[:, 0], XL, XR); t = ss((P[:, 1] - yU(xc) + 2) / 34)[:, None]; t2 = ss((np.abs(P[:, 0] - 798) - 70) / 30)[:, None]; c = (np.array([172, 146, 166]) * (1 - t) + np.array([244, 236, 244]) * t); c = c * (1 - .35 * t2) + np.array([236, 196, 204]) * .35 * t2; add('Sclera_' + nm[-1], pt(P, np.array(o)), np.array(f)[:, ::-1], srgb(c), keyf(P, o), flip=k == 'L')
    P, o, f = [], [], []; b0 = 0
    for hx, hy, r in ((15.5, -8, 10.5), (-20, 34, 4.)):
        cc = IC + [hx * sg, hy]; P += [cc] + [cc + r * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]; o += [BACK - .0022] * 25; f += [[b0, b0 + 1 + j, b0 + 1 + (j + 1) % 24] for j in range(24)]; b0 += 25
    add('Highlight_' + nm[-1], pt(np.array(P), np.array(o)), np.array(f)[:, ::-1], np.ones((len(P), 3)), {n: pt(np.array(P) + [a * sg * .5, b * .5], np.array(o)) for n, (a, b) in dx.items()}, flip=k == 'L')
# --- 입: 틈 위아래 선과 벌리기
mc = 627.; ML = spline([*[(x - 2.3, y) for x, y in MOUTH], *[(1258.6 - x - 2.3, y) for x, y in MOUTH[::-1][1:]]], 3.); HW = 79.; ym = lambda x: np.interp(x, ML[:, 0], ML[:, 1]); arc = lambda x: np.clip(1 - ((x - mc) / HW) ** 2, 0, 1)
def mouthmove(p, up_, dn, fix=None):
    x, y = p[:, 0], p[:, 1]; m = ym(np.clip(x, ML[0, 0], ML[-1, 0])); a = arc(x) ** .55; top = y < m if fix is None else np.where(fix == 0, y < m, fix > 0); dy = np.where(top, -up_ * a * ss(1 - (m - y) / 34), dn * a * ss(1 - (y - m) / 62)); return np.c_[x, y + dy]
def my(p): return GM.ev(np.clip(p[:, 0], 522, 736), np.clip(p[:, 1], 737, 838))
m = np.where(fr & (np.abs(pV[:, 0] - mc) < 84) & (pV[:, 1] > 745) & (pV[:, 1] < 852))[0]
mm = np.where(T == 3)[0]; fix = np.zeros(len(V), int); nu = (len(mm) + 2) // 2; fix[mm[:nu]] = 1; fix[mm[nu:]] = -1; print('입 위아래', nu, len(mm) - nu, pV[mm[:nu]].mean(0).round(1), pV[mm[nu:]].mean(0).round(1))
for nm, (u_, d_) in {'mouth_open': (5, 36), 'mouth_small': (3, 14)}.items():
    q0 = pV[m].copy(); hole = T[m] == 3; X = V.copy(); q1 = mouthmove(q0, u_, d_, fix[m]); X[m] = ray(q1, V[m, 1] + .004 * ss((q1[:, 1] - q0[:, 1]) / 30)); KEYS[nm] = X
prof = np.abs(ML[:, 0] - mc) / HW; wid = (.9 + 2.6 * ss((prof - .55) / .4)) * (.12 + .88 * ss((1 - prof) / .07)); ce = ss((prof - .15) / .6)[:, None]; cl = np.array([242, 142, 140]) * (1 - ce) + np.array([206, 40, 26]) * ce
for nm, sgn in (('Lip_top', -1), ('Lip_low', 1)):
    P = np.r_[ML + np.c_[0 * wid, -wid * (1 if sgn < 0 else .8)], (ML + np.c_[0 * wid, wid * (1 if sgn < 0 else .8)])[::-1]]; n = len(ML); Q = np.r_[ML + np.c_[0 * wid, -wid], ML, ML + np.c_[0 * wid, wid]]; o = np.r_[np.full(n, -.0006), np.full(n, -.0022 if sgn < 0 else -.0014), np.full(n, -.0006)]; f = [t for r in (0, 1) for i in range(n - 1) for t in ([r * n + i, r * n + i + 1, (r + 1) * n + i + 1], [r * n + i, (r + 1) * n + i + 1, (r + 1) * n + i])]
    ks = {}
    for kn, (u_, d_) in {'mouth_open': (5, 36), 'mouth_small': (3, 14)}.items(): dy = (-u_ if sgn < 0 else d_) * arc(Q[:, 0]) ** .55; q1 = Q + np.c_[0 * dy, dy]; ks[kn] = ray(q1, my(q1) + o + (.004 * ss(dy / 30)))
    add(nm, ray(Q, my(Q) + o), np.array(f), srgb(np.tile(cl, (3, 1))), ks)
a, b = np.meshgrid(np.linspace(-1, 1, 17), np.linspace(0, np.pi, 9)); g = []; f = []; nA, nR = 32, 6
for r in range(nR + 1):
    for j in range(nA): t = 2 * np.pi * j / nA; rr = r / nR; g.append((mc + 92 * rr * np.cos(t), 795 + 42 * rr * np.sin(t), .009 + .05 * np.sqrt(max(0, 1 - rr ** 2))))
for r in range(nR):
    for j in range(nA): x, y = r * nA + j, r * nA + (j + 1) % nA; f += [[x, y + nA, x + nA], [x, y, y + nA]]
g = np.array(g); base = my(g[:, :2]); add('MouthIn', ray(g[:, :2], base + g[:, 2]), np.array(f), srgb(np.tile([[120, 26, 34]], (len(g), 1))))
t = np.array([(mc + 40 * r * np.cos(a), 822 + 17 * r * np.sin(a), .022 - .008 * np.sqrt(1 - r ** 2 * .98)) for r in (0, .5, .8, 1.) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]); f = [q for r in range(3) for j in range(24) for q in ([r * 24 + j, (r + 1) * 24 + j, (r + 1) * 24 + (j + 1) % 24], [r * 24 + j, (r + 1) * 24 + (j + 1) % 24, r * 24 + (j + 1) % 24])]; add('Tongue', ray(t[:, :2], my(t[:, :2]) + t[:, 2]), np.array(f)[:, ::-1], srgb(np.tile([[232, 104, 112]], (len(t), 1))), {'mouth_small': ray(t[:, :2] - [0, 6], my(t[:, :2]) + t[:, 2])})
x = np.linspace(-52, 52, 21); t = np.r_[np.c_[mc + x, 772 + 0 * x, .012 + 0 * x], np.c_[mc + x, 790 - 5 * (x / 52) ** 2, .010 + 0 * x]]; f = [q for i in range(20) for q in ([i, i + 1, 22 + i], [i, 22 + i, 21 + i])]; add('Teeth', ray(t[:, :2], my(t[:, :2]) + t[:, 2]), np.array(f), srgb(np.tile([[250, 246, 244]], (len(t), 1))))
# --- 구멍 테두리 두께
bV, bF, bC, bK = [], [], [], {k: [] for k in KEYS}; n0 = len(V)
for tg_, dep, colr, sc in ((1, .013, (214, 132, 120), 1.03), (2, .013, (214, 132, 120), 1.03), (3, .010, (150, 40, 44), 1.0)):
    i = np.where(T == tg_)[0]; c0 = V[i].mean(0); b1 = len(V) + sum(len(x) for x in bV)
    ed = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; ih = np.zeros(len(V), bool); ih[i] = True; ed = ed[ih[ed].all(1)]; ks = ed[:, 0] * len(V) + ed[:, 1]; rv = ed[:, 1] * len(V) + ed[:, 0]; ed = ed[~np.isin(ks, rv)]; mp = {a: b1 + j for j, a in enumerate(i)}
    bk = lambda X: X[i] + np.c_[(X[i, 0] - c0[0]) * (sc - 1), np.full(len(i), dep), (X[i, 2] - c0[2]) * (sc - 1)]; bV.append(bk(V)); bC.append(np.tile(srgb(colr), (len(i), 1)))
    for k in KEYS: bK[k].append(bk(KEYS[k]))
    for a, b in ed: bF += [[b, a, mp[a]], [b, mp[a], mp[b]]]
V2 = np.concatenate([V, *bV]); C2 = np.concatenate([C, *bC]); F2 = np.r_[F, bF]; add('Head', V2, F2, C2, {k: np.concatenate([KEYS[k], *bK[k]]) for k in KEYS})
for p in PARTS.values(): p['v'] = zmap(p['v']); p['keys'] = {k: zmap(x) for k, x in p['keys'].items()}
pickle.dump(PARTS, open('work/face3.pkl', 'wb')); print({k: (len(p['v']), len(p['f'])) for k, p in PARTS.items()})
