"""파츠판 v3: 정수리를 둥근 지붕 하나로 새로 덮고(가르마와 결은 직접 만든다), 손을 소매 안에 제대로 넣는다. asm_v2.pkl을 읽어 asm.pkl을 쓴다."""
import pickle, sys, numpy as np; from PIL import Image; from scipy import ndimage as ND; from scipy.spatial import cKDTree
O = pickle.load(open('work/f/asm_v2.pkl', 'rb')); ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1)); rng = np.random.default_rng(7)
def sample(p, k=4): g = [(i / k + 1 / (3 * k), j / k + 1 / (3 * k)) for i in range(k) for j in range(k - i)]; T = p['v'][p['f']]; return np.concatenate([T[:, 0] * (1 - a - b) + T[:, 1] * a + T[:, 2] * b for a, b in g])
def samplec(p, k=5):  # 점과 색
    I = np.asarray(Image.open(p['img']).convert('RGB')).astype('f4'); H, W = I.shape[:2]; g = [(i / k + 1 / (3 * k), j / k + 1 / (3 * k)) for i in range(k) for j in range(k - i)]; T = p['v'][p['f']]; U = np.asarray(p['uv']); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    q = lambda A: np.concatenate([A[:, 0] * (1 - a - b) + A[:, 1] * a + A[:, 2] * b for a, b in g]); u = q(U); return q(T), I[((1 - u[:, 1]) * H).astype(int).clip(0, H - 1), (u[:, 0] * W).astype(int).clip(0, W - 1)], np.tile(n, (len(g), 1))
def normals(v, f): e = v[f]; m = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]); N = np.stack([np.bincount(f.ravel(), np.repeat(m[:, i], 3), len(v)) for i in range(3)], 1); return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
# ---------- 정수리
C0 = np.array([-1.5, 10., -112.]); RS = 1.25  # 원판 그림: 가운데에서 1도 = 1.25칸, 앞이 위쪽(-)
K = 150; polar = lambda q: (lambda d, r: (np.degrees(np.arccos(np.clip(d[:, 2] / r, -1, 1))), np.arctan2(d[:, 0], -d[:, 1]), r))(q - C0, np.linalg.norm(q - C0, axis=1))  # 각도, 방위(0=앞), 거리
def disc(q): a, p, r = polar(q); return a * np.sin(p) * RS + K, -a * np.cos(p) * RS + K, r, a, p
def shellmap(p, amax=105):
    x, y, r, a, _ = disc(sample(p, 7)); m = a < amax; M = np.full((2 * K + 1,) * 2, -1.); np.maximum.at(M, (y[m].round().astype(int), x[m].round().astype(int)), r[m]); h = M < 0; d, (i, j) = ND.distance_transform_edt(h, return_indices=True); F = M[i, j]; F[d > 4] = np.nan; return F
RB, RH = shellmap(O['Bangs']), shellmap(O['HairBack']); at = lambda M, x, y: ND.map_coordinates(M, [y, x], order=1, mode='nearest')
# 뒷머리가 앞머리를 뚫고 나오지 않게, 앞쪽에서는 앞머리 밑으로 넣는다
v = O['HairBack']['v']; x, y, r, a, p = disc(v); rb = at(ND.minimum_filter(np.nan_to_num(RB, nan=999.), 3), x, y); w = 1 - ss((v[:, 1] - 8) / 22); m = (a < 100) & (rb < 900); own = at(ND.maximum_filter(np.nan_to_num(RH), 3), x, y); q = np.minimum((rb - 2.6) / np.maximum(own, 1), 1); k = np.where(m, w * (1 - q), 0) * ss((r / np.maximum(own, 1) - .5) / .3); O['HairBack']['v'] = v = C0 + (v - C0) * (1 - k)[:, None]; print('앞머리 밑으로 넣은 점', int((k > .01).sum()))
v = O['Bangs']['v']; x, y, r, a, p = disc(v); lim = at(ND.minimum_filter(np.nan_to_num(RH, nan=999.), 5), x, y) - 6; m = (v[:, 1] > 16) & (lim < 900) & (r > lim); w = ss((v[:, 1] - 16) / 10); v[m] += w[m, None] * ((C0 + (v[m] - C0) * (lim[m] / r[m])[:, None]) - v[m]); O['Bangs']['v'] = v; RB = shellmap(O['Bangs'])
RH = shellmap(O['HairBack']); U_ = np.fmax(RB, RH); yy, xx = np.mgrid[:2 * K + 1, :2 * K + 1]; aa = np.hypot(xx - K, yy - K) / RS; ph = np.arctan2(xx - K, K - yy)
AF, AS, AB = 47., 60., 83.; ab_ = lambda p: np.where(np.cos(p) > 0, AS + (AF - AS) * np.cos(p) ** 2, AS + (AB - AS) * np.abs(np.cos(p)) ** 1.1); abm = ab_(ph)
G = np.where(np.isfinite(U_), U_, np.nanmedian(U_)); L1 = ND.gaussian_filter(np.maximum(G, ND.gaussian_filter(G, 5)), 9); L2 = ND.gaussian_filter(G, 2.5); e = ss((abm - aa) / 20); D_ = L2 * (1 - e) + (L1 + 1.2 + 3.2 * ss((abm - aa) / 45)) * e; D_ = ND.gaussian_filter(D_, 2.)
V0 = 30.  # 가마 자리(원판에서 가운데 뒤쪽)
def strand(X, Y):  # 결 번호와 결을 따라간 길이. X,Y = 원판 좌표(가운데 0, 앞이 -)
    s = np.abs(X); fw = V0 - Y; i1 = fw / (1 + .42 * (s / 60) ** 1.35); an = np.arctan2(-fw, s); i2 = -an * 46; f = fw > 0; return np.where(f, i1, i2), np.where(f, s, np.hypot(s, fw))
T_ = rng.standard_normal((2, 8, 4096))
def noise(i, side, per, o):  # 부드러운 1차원 잡음
    t = i / per + 1000; j = np.floor(t).astype(int); f = t - j; f = f * f * (3 - 2 * f); R = T_[:, o]; return R[side, j % 4096] * (1 - f) + R[side, (j + 1) % 4096] * f
def hair(X, Y):
    i, l = strand(X, Y); sd = (X > 0).astype(int); wob = 1.6 * noise(l, sd, 26, 7); i = i + wob * ss(l / 20); return i, l, sd
NR, NS = 27, 84; rr = (np.arange(1, NR + 1) / NR) ** .92; pp = np.arange(NS) / NS * 2 * np.pi; A = (rr[:, None] * (ab_(pp) + 1.5)[None]); PX = A * np.sin(pp) * RS; PY = -A * np.cos(pp) * RS; X = np.r_[0, PX.ravel()]; Y = np.r_[0, PY.ravel()]; AA = np.r_[0, A.ravel()]; PH = np.r_[0, np.tile(pp, NR)]
R_ = at(D_, X + K, Y + K); i, l, sd = hair(X, Y); edge = ss((ab_(PH) - AA) / 14); part = np.exp(-(X / 3.4) ** 2) * ss((V0 + 6 - Y) / 14); R_ = R_ + edge * (.75 * noise(i, sd, 9, 0) + .4 * noise(i, sd, 4.5, 1)) * ss(l / 9) - 2.2 * part * (.35 + .65 * edge) - 2.4 * ss((AA - ab_(PH) + 2.2) / 3.4) + .35
dr = lambda a, p: np.stack([np.sin(np.radians(a)) * np.sin(p), -np.sin(np.radians(a)) * np.cos(p), np.cos(np.radians(a))], -1)
V = C0 + dr(AA, PH) * R_[:, None]; F = [(0, 1 + j, 1 + (j + 1) % NS) for j in range(NS)]
for q in range(NR - 1):
    for j in range(NS): p0, p1, q0, q1 = 1 + q * NS + j, 1 + q * NS + (j + 1) % NS, 1 + (q + 1) * NS + j, 1 + (q + 1) * NS + (j + 1) % NS; F += [(p0, q0, p1), (p1, q0, q1)]
F = np.array(F); e_ = V[F]; F = F if (np.einsum('ij,ij->i', np.cross(e_[:, 1] - e_[:, 0], e_[:, 2] - e_[:, 0]), e_.mean(1) - C0) > 0).mean() > .5 else F[:, ::-1]; US = AB + 4; UVv = np.c_[X / (2 * US * RS) + .5, .5 - Y / (2 * US * RS)]
# 덮이는 자리의 옛 머리카락은 지붕 밑으로 내린다
for n in ('Bangs', 'HairBack'):
    v = O[n]['v']; x, y, r, a, p = disc(v); own = at(ND.maximum_filter(np.nan_to_num(shellmap(O[n])), 5), x, y); q = np.minimum((at(D_, x, y) - 2.6) / np.maximum(own, 1), 1); m = own > 0; w = ss((ab_(p) - .5 - a) / 6) * (1 - q) * m * ss((r / np.maximum(own, 1) - .5) / .3); v = C0 + (v - C0) * (1 - w)[:, None]; m = w > .01; O[n]['v'] = v; O[n]['nr'] = normals(v, np.asarray(O[n]['f'])) if n == 'HairBack' and O[n].get('nr') is not None else O[n]['nr']; print(n, '지붕 밑으로', int(m.sum()))
# 색: 원화의 앞머리 색과 뒷머리 색을 밝기 순서로 늘어놓고 결 무늬로 고른다
lum = lambda c: c @ np.array([.3, .55, .15]); ART = np.asarray(Image.open('ref/queen_original.png').convert('RGB')).astype('f8'); yy2, xx2 = np.mgrid[:ART.shape[0], :ART.shape[1]]; from PIL import ImageDraw
SK = [(372, 212), (410, 205), (455, 200), (500, 205), (522, 215), (530, 240), (548, 280), (575, 335), (610, 385), (655, 430), (690, 465), (655, 480), (650, 520), (665, 590), (650, 625), (600, 670), (540, 710), (460, 745), (380, 715), (290, 655), (235, 620), (218, 560), (212, 500), (200, 470), (185, 450), (250, 418), (300, 385), (340, 345), (362, 295), (370, 240)]
q = Image.new('L', (ART.shape[1] * 4, ART.shape[0] * 4)); ImageDraw.Draw(q).polygon([((317.6 + a * .2329) * 4, (40 + b * .2329) * 4) for a, b in SK], fill=255); face = ND.binary_dilation(np.asarray(q.resize(ART.shape[1::-1], Image.BOX)) > 100, iterations=1)
pearl = (ART[..., 0] - ART[..., 2] < 20) & ((xx2 < 348) | (xx2 > 498) | (yy2 > 178)); hm = (lum(ART) > 78) & ~face & ~ND.binary_dilation(ND.binary_opening(pearl, iterations=1), iterations=2); hm[:44] &= (np.abs(xx2[:44] - 424) < 32); hm &= np.abs(xx2 - 420) < np.interp(yy2, [40, 60, 78, 110, 130, 330], [40, 66, 80, 96, 104, 130]); HM = ND.binary_erosion(ND.binary_opening(hm, iterations=1), iterations=1)
dh, (j_, i_) = ND.distance_transform_edt(~HM, return_indices=True); AF_ = ART[j_, i_]; AF_ = np.where(HM[..., None], ART, np.stack([ND.gaussian_filter(AF_[..., c], 1.2) for c in range(3)], -1)); Image.fromarray(AF_[30:330, 270:580].astype('u1')).save('work/p/_artfill.png')
def ramp_of(c): c = c[np.argsort(lum(c))]; k = len(c); return np.stack([c[int(t * k):int(t * k) + k // 24 + 1].mean(0) for t in np.linspace(.03, .95, 24)])
q = np.zeros_like(HM); q[50:150, 345:500] = 1; fr = ramp_of(ART[HM & q]); ph_, ch, nh = samplec(O['HairBack']); x, y, r, a, q = disc(ph_); bk = ramp_of(ch[(np.cos(q) < -.5) & (a > AB - 6) & (a < AB + 25) & (np.einsum('ij,ij->i', nh, ph_ - C0) > 0)]); bk = bk * .7 + fr * .3; fr = fr * .85 + bk * .15; print('앞 색', fr[[0, 8, 16, 23]].round(), '뒤 색', bk[[0, 8, 16, 23]].round())
x, y, r, a, q = disc(ph_); m = (np.cos(q) < .1) & (a > ab_(q) + 4) & (a < ab_(q) + 18) & (np.einsum('ij,ij->i', nh, ph_ - C0) > 0) & (r > at(np.nan_to_num(RH), x, y) - 4); bn = ((q[m] % (2 * np.pi)) / (2 * np.pi) * 72).astype(int) % 72; sm_ = np.bincount(bn, lum(ch[m]), 72); ct = np.bincount(bn, minlength=72); LP = ND.gaussian_filter1d(np.interp(np.arange(72), np.nonzero(ct)[0], sm_[ct > 0] / ct[ct > 0]), 1.6, mode='wrap'); VT = np.interp(LP, lum(bk), np.arange(24)) / 23
def paint(TX, TY):  # 원판 자리의 머리카락 색
    i, l, sd = hair(TX, TY); gl = noise(l, sd, 30, 6); val = .58 + .13 * noise(i, sd, 9, 0) + .12 * noise(i, sd, 4.5, 1) + .09 * noise(i + .3 * gl, sd, 2., 2) + .06 * noise(i, sd, .9, 3) + .04 * noise(i, sd, .45, 4)
    band = np.exp(-((l - 27 - 3 * noise(i, sd, 5, 5)) / 9.) ** 2); val += .22 * band - .08 * np.exp(-((l - 50) / 12) ** 2); pt = np.exp(-(TX / (1.1 + .5 * ss((V0 - TY) / 60))) ** 2) * ss((V0 + 3 - TY) / 10); val -= .40 * pt + .14 * np.exp(-(TX / 6.) ** 2) * ss((V0 + 8 - TY) / 20); ta_ = np.hypot(TX, TY) / RS; tp_ = np.arctan2(TX, -TY) % (2 * np.pi); val += (np.interp(tp_ / (2 * np.pi) * 72 - .5, np.arange(-1, 73), np.r_[VT[-1], VT, VT[0]]) - .58) * ss((ta_ - 42) / 38) * ss((TY - 22) / 30); val = val.clip(0, 1) * 23
    pick = lambda R: np.stack([np.interp(val, np.arange(24), R[:, c]) for c in range(3)], -1); w = ss((TY + 20) / 60)[..., None]; return pick(fr) * (1 - w) + pick(bk) * w
def texels(p, S):  # 그림 칸마다의 자리와 면 방향
    T = p['v'][p['f']]; U = np.asarray(p['uv']); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; R_, C_, P_, N_ = [], [], [], []; vs = vsmooth(p)
    for t in range(len(T)):
        a, b, c = np.c_[U[t][:, 0] * S - .5, (1 - U[t][:, 1]) * S - .5]; lo = np.floor(np.minimum(np.minimum(a, b), c)).astype(int).clip(0, S - 1); hi = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int).clip(0, S - 1); D = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(D) < 1e-6: continue
        X, Y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)); l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / D; l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / D; l3 = 1 - l1 - l2; m = np.minimum(np.minimum(l1, l2), l3) > -.02 - .5 / max(np.sqrt(abs(D)), 2)
        L = np.stack([l1[m], l2[m], l3[m]], 1).clip(0, 1); L /= L.sum(1, keepdims=True); R_.append(Y[m]); C_.append(X[m]); P_.append(L @ T[t]); N_.append(L @ vs[p['f'][t]])
    return tuple(np.concatenate(q) for q in (R_, C_, P_, N_))
def vsmooth(p, it=2):  # 겹친 면끼리도 이어서 부드러운 앞면 정도(0..1)
    v, f = p['v'], np.asarray(p['f']); e = v[f]; n = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]); ar = np.linalg.norm(n, axis=1) + 1e-9; w = np.bincount(f.ravel(), np.repeat(ar, 3), len(v)) + 1e-9; q = np.abs(n[:, 1]) / ar
    for _ in range(it): u = np.bincount(f.ravel(), np.repeat(q * ar, 3), len(v)) / w; q = u[f].mean(1)
    return u
BI = np.asarray(Image.open('work/f/g_bangs.png').convert('RGB')).astype('f4').copy(); S = BI.shape[0]; done = np.zeros((S, S), bool); HT = dict(v=V, f=F); q = np.concatenate([sample(O['Bangs'], 7), sample(O['Curls'], 7), sample(HT, 6)]); ix = ((q[:, 0] + 130) * 1.5).astype(int); iz = (-q[:, 2] * 1.5).astype(int); ZB = np.full((560, 400), 1e3); m = (ix >= 0) & (ix < 400) & (iz >= 0) & (iz < 560); np.minimum.at(ZB, (iz[m], ix[m]), q[m, 1]); ZB = ND.grey_closing(ZB, 3); ZM = ND.gaussian_filter(np.minimum(ND.maximum_filter(ZB, 5), ZB + 25), 1.)
for n in ('Bangs', 'Curls'):
    r_, c_, p_, n_ = texels(O[n], S); ny = n_; zi, xi = (-p_[:, 2] * 1.5).clip(0, 559), ((p_[:, 0] + 130) * 1.5).clip(0, 399); vis = 1 - ss((p_[:, 1] - ND.map_coordinates(ZM, [zi, xi], order=1) - 5) / 9); dd = ND.map_coordinates(dh, [-p_[:, 2] - .5, p_[:, 0] + 422.6 - .5], order=1); wf = ss((ny - .34) / .32) * vis * (1 - ss((dd - 3) / 6)); ac = np.stack([ND.map_coordinates(AF_[..., c], [-p_[:, 2] - .5, p_[:, 0] + 422.6 - .5], order=1, mode='nearest') for c in range(3)], -1)
    rl = np.interp(lum(ac), lum(fr), np.arange(24)); rc = np.stack([np.interp(rl, np.arange(24), fr[:, c]) for c in range(3)], -1); br = ss((lum(ac) - lum(fr)[-1]) / 25)[:, None]; gy = .9 * ss((ac[:, 2] - ac[:, 1] + 13) / 14)[:, None] * (1 - .6 * br); ac = ac * (1 - gy) + rc * gy
    x, y, r, a, q = disc(p_); pc = paint(x - K, y - K) * (.88 + .12 * vis)[:, None]; old = BI[r_, c_]; c = ac * wf[:, None] + pc * (1 - wf[:, None]); k = ss((p_[:, 2] + 236) / 8)[:, None] if n == 'Curls' else 1.; c = c * k + old * (1 - k); BI[r_, c_] = c; done[r_, c_] = 1
d, (i, j) = ND.distance_transform_edt(~done, return_indices=True); m = (d > 0) & (d < 5); BI[m] = BI[i[m], j[m]]; Image.fromarray(BI.clip(0, 255).astype('u1')).save('work/f/g_bangs3.png', compress_level=3)
for n in ('Bangs', 'Curls'): O[n]['img'] = 'work/f/g_bangs3.png'
# 뒷머리 꼭대기에서 비치는 갈색 속면도 같은 결로 칠한다
q = O['HairBack']; fc = q['v'][np.asarray(q['f'])].mean(1); sel = disc(fc)[3] < 104; r_, c_, p_, n_ = texels(dict(v=q['v'], f=np.asarray(q['f'])[sel], uv=np.asarray(q['uv'])[sel]), 4096 if False else Image.open(q['img']).size[0]); HI = np.asarray(Image.open(q['img']).convert('RGB')).astype('f4').copy(); x, y, r, a, z = disc(p_); pc = paint(x - K, y - K); old = HI[r_, c_]; dk = ss((lum(bk)[9] - lum(old)) / 25); w = (np.maximum(1 - ss((a - ab_(z)) / 16), dk * (1 - ss((a - 94) / 8))))[:, None]; dn = np.zeros(HI.shape[:2], bool); HI[r_, c_] = old * (1 - w) + pc * w; dn[r_, c_] = 1; Image.fromarray(HI.clip(0, 255).astype('u1')).save('work/f/g_hair3.png', compress_level=3); q['img'] = 'work/f/g_hair3.png'; ph_, ch, nh = samplec(q)
S = 1536; g = (np.arange(S) + .5) / S; TX, TY = np.meshgrid((g - .5) * 2 * US * RS, (g - .5) * 2 * US * RS); ta = np.hypot(TX, TY) / RS; tp = np.arctan2(TX, -TY); I = paint(TX, TY)
# 가장자리는 바로 밑 머리카락의 색으로 이어 준다
pb, cb, nb = samplec(O['Bangs'], 7); Pt = C0 + dr(ta.ravel(), tp.ravel()) * at(D_, TX.ravel() + K, TY.ravel() + K)[:, None]; m = (ta > ab_(tp) - 13).ravel() & (ta < ab_(tp) + 4).ravel(); ap = np.concatenate([pb, ph_]); ac = np.concatenate([cb, ch]); an_ = np.concatenate([nb, nh]); x, y, r, a, q = disc(ap); k = (a < 90) & (np.einsum('ij,ij->i', an_, ap - C0) > 0); d, j = cKDTree(ap[k]).query(Pt[m], k=6, workers=8); wt = 1 / (d + .3); near = (ac[k][j] * wt[..., None]).sum(1) / wt.sum(1)[:, None]
J = I.reshape(-1, 3).copy(); w = ss((ta.ravel()[m] - ab_(tp).ravel()[m] + 9) / 8)[:, None]; J[m] = J[m] * (1 - w) + near * w; I = J.reshape(S, S, 3); Image.fromarray(I.clip(0, 255).astype('u1')).save('work/f/g_cap.png')
O['HairTop'] = dict(v=V, f=F, uv=UVv[F], nr=normals(V, F), img='work/f/g_cap.png', keys={})
if '--cap' not in sys.argv: SH = 11.; exec(open('scripts/pasm3h.py', encoding='utf-8').read())
pickle.dump(O, open('work/f/asm.pkl', 'wb')); print('면', sum(len(p['f']) for p in O.values()))
