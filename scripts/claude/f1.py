"""1단계: 눈, 눈썹, 입 자리의 울퉁불퉁한 면을 떼고 매끈한 살로 다시 채운다. 눈과 입은 실제로 뚫는다. 결과 work/face1.npz(점, 면, 그림 자리), part/head/clean.png(이목구비를 지운 살 그림)"""
import sys; sys.path.insert(0, 'scripts')
from facelib import *
from scipy.spatial import Delaunay, cKDTree
from scipy import ndimage as N
_q = np.load('work/headM_outer.npz'); v, f = _q['v'].copy(), _q['f']; th, z, r = cyl(v); A = np.degrees(th)
# 영역: (각도, 높이)의 둥근 네모
ze = lambda y: ray((625, y), np.array(-.3))[2]
REG = {'R': (39., (ze(362) + ze(612)) / 2, 31., (ze(362) - ze(612)) / 2 + .012), 'L': (-39., (ze(362) + ze(612)) / 2, 31., (ze(362) - ze(612)) / 2 + .012), 'M': (0., ze(784), 21., .040)}
def rad(k, a, zz, e=3.): a0, z1, ha, hz = REG[k]; return (np.abs((a - a0) / ha) ** e + np.abs((zz - z1) / hz) ** e) ** (1 / e)
R0 = .3; pq = lambda t, zz: np.c_[t * R0, zz]; FF = {}
for k in REG:
    q = rad(k, A, z); m = (q > 1.0) & (q < 1.45) & (r > .2)
    for k2 in REG: m &= (rad(k2, A, z) > 1.0)
    if k != 'M': m &= ~((np.abs(A) > 66) & (z < ze(515)) & (z > ze(720)))  # 귀는 빼고
    i = np.where(m)[0]; h = pq(th[i], z[i]); cell = np.unique((h / .009).round().astype(int), axis=0, return_inverse=True)[1].ravel(); o = np.argsort(-r[i]); _, first = np.unique(cell[o], return_index=True); i = i[o[first]]
    F = RBFInterpolator(pq(th[i], z[i]), r[i], kernel='thin_plate_spline', smoothing=2e-5, neighbors=None); FF[k] = F; print(k, '기준점', len(i), '남은 차이', np.abs(F(pq(th[i], z[i])) - r[i]).max().round(4), '가운데 반지름', F(pq(np.radians([REG[k][0]]), [REG[k][1]])).round(3))
np.seterr(all='ignore')
def hit(k, p):
    """그림 자리 p에서 쏜 선이 매끈한 살과 만나는 점"""
    p = np.asarray(p, float); y = np.linspace(-.40, .02, 90); g = np.stack([np.hypot(*ray(p, yy)[:, :2].T) - FF[k](pq(np.arctan2(ray(p, yy)[:, 0], -yy), ray(p, yy)[:, 2])) for yy in y]); s = g <= 0; j = np.argmax(s, 0); no = ~s.any(0); j[no] = np.argmin(g[:, no], 0); j = j.clip(1); e = np.arange(len(p)); g0, g1 = g[j - 1, e], g[j, e]; t = np.where(no, 1, (g0 / (g0 - g1)).clip(0, 1)); return ray(p, 0 * p[:, 0] + y[j - 1] + (y[j] - y[j - 1]) * t)
# 뚫을 구멍: 눈은 위쪽을 속눈썹 밑으로 조금 올린다
up = spline(EYE_UP, 3); lo = spline(EYE_LO, 3); w = np.sin(np.pi * np.linspace(0, 1, len(up))) ** .6; up2 = up - np.c_[0 * w, 5 * w]; eyeR = np.r_[up2[:-1], lo[:-1]]
ml = spline([*MOUTH, *[(1258.6 - x, y) for x, y in MOUTH[::-1][1:]]], 3); ml = ml[1:-1] - [2.3, 0]; s = np.sin(np.pi * np.linspace(0, 1, len(ml))) ** .5; mo = np.r_[ml - np.c_[0 * s, .5 * s], (ml + np.c_[0 * s, .5 * s])[::-1][1:-1]]
HOLE = {'R': eyeR, 'L': mir(eyeR), 'M': mo}; tri = f; V = [v]; nv = len(v); Fn = []; tag = [np.zeros(len(v), 'i4')]
gone = np.zeros(len(f), bool); MOV = []
for k in REG:
    q = rad(k, A, z); near = np.abs(r - FF[k](pq(th, z)).clip(.1, .5)) < .075 if False else r > .19; inr = (q < 1.) & near & (v[:, 1] < 0); g = inr[f].any(1) & (np.abs(th[f].max(1) - th[f].min(1)) < 1); gone |= g; E = f[g]; ed = np.r_[E[:, [0, 1]], E[:, [1, 2]], E[:, [2, 0]]]; key = np.sort(ed, 1); _, inv, cnt = np.unique(key[:, 0] * nv + key[:, 1], return_inverse=True, return_counts=True); bd = ed[cnt[inv.ravel()] == 1]
    nx = {}
    for a, b in bd: nx.setdefault(a, []).append(b)
    loops = []; seen = set()
    for a in nx:
        if a in seen: continue
        L = [a]; seen.add(a)
        while True:
            n = [b for b in nx.get(L[-1], []) if b not in seen]
            if not n: break
            L.append(n[0]); seen.add(n[0])
        loops.append(L)
    loops.sort(key=len, reverse=True); L = np.array(loops[0]); print(k, '뗀 면', g.sum(), '고리', [len(x) for x in loops][:6]); P2 = pq(th[L], z[L]); PO = P2.copy()
    for _ in range(40): P2 = P2 * .5 + .25 * (np.roll(P2, 1, 0) + np.roll(P2, -1, 0))  # 톱니 가장자리를 편다
    t_ = P2[:, 0] / R0; rr = r[L]
    for _ in range(40): rr = rr * .5 + .25 * (np.roll(rr, 1) + np.roll(rr, -1))
    MOV.append((L, np.c_[np.sin(t_) * rr, -np.cos(t_) * rr, P2[:, 1]])); hp = hit(k, HOLE[k]); ht, hz, _ = cyl(hp); H2 = pq(ht, hz)
    # 눈 둘레 동심원 고리 다섯 + 그 바깥은 고른 점
    T = cKDTree(H2); cen = H2.mean(0); rings = []
    if k == 'M': dirs = None
    pts = []; step = .0042
    for j, off in enumerate((.0028, .0062, .0104, .0152)):
        # 구멍 외곽을 바깥으로 밀고, 너무 가까운 점은 뺀다
        C2 = np.r_[H2, H2[:1]]; sL = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C2, axis=0), axis=1))]; q_ = np.linspace(0, sL[-1], 400, endpoint=False); B2 = np.stack([np.interp(q_, sL, C2[:, i]) for i in (0, 1)], 1); tg = np.roll(B2, -3, 0) - np.roll(B2, 3, 0); nr = np.c_[tg[:, 1], -tg[:, 0]]; nr /= np.linalg.norm(nr, axis=1, keepdims=True); area = (B2[:, 0] * np.roll(B2[:, 1], -1) - np.roll(B2[:, 0], -1) * B2[:, 1]).sum(); nr *= np.sign(area)
        cand = np.concatenate([B2 + off * np.c_[np.cos(t0) * nr[:, 0] - np.sin(t0) * nr[:, 1], np.sin(t0) * nr[:, 0] + np.cos(t0) * nr[:, 1]] for t0 in np.linspace(-1.2, 1.2, 13)]); dd = cKDTree(B2).query(cand)[0]; cand = cand[(dd > off * .985) & ~inside(H2, cand)]; keep = []; gap = .0032 + .0004 * j
        while len(cand): keep.append(cand[0]); cand = cand[np.linalg.norm(cand - cand[0], axis=1) > gap]
        pts.append(np.array(keep))
    ring = np.concatenate(pts); lo_, hi_ = P2.min(0), P2.max(0); gx, gy = np.meshgrid(np.arange(lo_[0], hi_[0], step), np.arange(lo_[1], hi_[1], step * .866)); gx[1::2] += step / 2; G = np.c_[gx.ravel(), gy.ravel()]; far = np.where(inside(H2, G), 0, T.query(G)[0]); G = G[(far > .0152 + step * .6) & inside(P2, G) & (cKDTree(P2).query(G)[0] > .0026)]; ring = ring[inside(P2, ring) & (cKDTree(P2).query(ring)[0] > .0022)]
    X = np.r_[P2, H2, ring, G]; dl = Delaunay(X).simplices; m = X[dl].mean(1); dl = dl[inside(P2, m) & ~inside(H2, m)]; a, b, c_ = X[dl[:, 0]], X[dl[:, 1]], X[dl[:, 2]]; ar = (b[:, 0] - a[:, 0]) * (c_[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c_[:, 0] - a[:, 0]); dl = dl[np.abs(ar) > 1e-9]; ar = ar[np.abs(ar) > 1e-9]; dl[ar < 0] = dl[ar < 0][:, ::-1]
    es = {tuple(sorted(e)) for t in dl for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}; nl, nh = len(P2), len(H2); print('   빠진 바깥 모서리', sum(tuple(sorted((i, (i + 1) % nl))) not in es for i in range(nl)), '빠진 구멍 모서리', sum(tuple(sorted((nl + i, nl + (i + 1) % nh))) not in es for i in range(nh)), '새 점', len(X) - nl)
    Y = X[nl:]; t_ = Y[:, 0] / R0; rr = FF[k](Y); N3 = np.c_[np.sin(t_) * rr, -np.cos(t_) * rr, Y[:, 1]]; mp = np.r_[L, nv + sum(len(x) for x in V[1:]) + np.arange(len(Y))]; V.append(N3); q = np.zeros(len(Y), 'i4'); q[:nh] = {'R': 1, 'L': 2, 'M': 3}[k]; tag.append(q); Fn.append(mp[dl])
for L, q in MOV: v[L] = q
V = np.concatenate(V); T_ = np.concatenate(tag); F = np.r_[f[~gone], *Fn]
# 방향 맞추기: 원래 면과 같은 쪽
nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); out = (nn * V[F].mean(1) * [1, 1, 0]).sum(1); k0 = len(f) - gone.sum(); print('원래 면 바깥 비율', (out[:k0] > 0).mean().round(3), '새 면', (out[k0:] > 0).mean().round(3))
if (out[:k0] > 0).mean() > .5: 
    s_ = out[k0:] < 0; F[k0:][s_] = F[k0:][s_][:, ::-1]
else: s_ = out[k0:] > 0; F[k0:][s_] = F[k0:][s_][:, ::-1]
# 이어 붙인 자리만 살짝 민다
new = np.zeros(len(V), bool); new[len(v):] = True; seam = np.zeros(len(V)); bl = np.unique(np.concatenate([x[x < len(v)] for x in [np.unique(q) for q in Fn]])); dS = cKDTree(V[bl]).query(V)[0]; seam = np.exp(-(dS / .012) ** 2) * (dS < .035); hol = T_ > 0; seam = np.maximum(seam, (dS < .006) * 1.)
import scipy.sparse as SP
E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; M = SP.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V),) * 2).tocsr(); M = ((M + M.T) > 0).astype('f8'); M = SP.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M
for i in range(90): V += (M @ V - V) * (.5 * seam * ~hol)[:, None]
use = np.unique(F); mp = -np.ones(len(V), 'i8'); mp[use] = np.arange(len(use)); V, F, T_ = V[use], mp[F], T_[use]
# 살 그림: 이목구비를 지우고 둘레 살색으로 채운다
I = np.asarray(Image.open('part/head/out_front.png').convert('RGB')).astype('f8'); H_, W_ = I.shape[:2]; yy, xx = np.mgrid[:H_, :W_]; Q = np.c_[xx.ravel(), yy.ravel()]
def msk(ps, g): 
    m = np.zeros((H_, W_), bool)
    from PIL import ImageDraw
    im = Image.new('L', (W_, H_)); d = ImageDraw.Draw(im)
    for p in ps: d.polygon([tuple(q) for q in p], fill=255)
    return N.binary_dilation(np.asarray(im) > 0, iterations=g)
eR = [poly(LASH), poly([EYE_UP, EYE_LO]), *[np.array(t, float) for t in TINY], [(905, 536), (940, 540), (940, 556), (900, 560)], [(822, 586), (875, 572), (905, 566), (905, 582), (875, 600), (835, 602)]]; cr = spline(CREASE); crp = np.r_[cr + [0, -3], (cr + [0, 3])[::-1]]; lp = [(698, 520), (735, 474), (770, 456), (830, 460), (880, 470), (925, 494), (905, 510), (740, 520), (706, 530)]
m = msk(eR, 6) | msk([mir(p) for p in eR], 6) | msk([poly(BROW), mir(poly(BROW))], 7) | msk([crp, mir(crp), lp, mir(lp)], 3)
mm = np.r_[ml + [0, -3], (ml + [0, 3])[::-1]]; m |= msk([mm, [(543, 761), (566, 764), (566, 784), (548, 780)], [(1258.6 - x, y) for x, y in ((543, 761), (566, 764), (566, 784), (548, 780))]], 3)
B = I.copy(); w = (~m).astype('f8'); B *= w[..., None]; lev = I * 0; done = np.zeros((H_, W_))
# 넓은 붓에서 좁은 붓으로 겹쳐 채우기
fill = None
for s in (60, 30, 15, 8, 4, 2):
    a = np.stack([N.gaussian_filter(B[..., i], s) for i in range(3)], -1); b = N.gaussian_filter(w, s)[..., None]; e = a / np.maximum(b, 1e-6); t = np.clip(b * 2.2, 0, 1); fill = e if fill is None else fill * (1 - t) + e * t
C = np.where(m[..., None], fill, I); g = np.stack([N.gaussian_filter(C[..., i], 5) for i in range(3)], -1); soft = N.gaussian_filter(N.binary_dilation(m, iterations=4).astype('f8'), 4)[..., None]; C = C * (1 - soft) + g * soft; Image.fromarray(C.clip(0, 255).astype('u1')).save('part/head/clean.png')
np.savez('work/face1.npz', V=V, F=F, T=T_, **{f'h{k}': hit(k, HOLE[k]) for k in HOLE}); print('점', len(V), '면', len(F))
gx, gy = np.arange(660, 984, 6.), np.arange(362, 626, 6.); GX, GY = np.meshgrid(gx, gy, indexing='ij'); g = np.c_[GX.ravel(), GY.ravel()]; mx, my = np.arange(520, 741, 6.), np.arange(735, 841, 5.); MX, MY = np.meshgrid(mx, my, indexing='ij')
np.savez('work/depth.npz', gx=gx, gy=gy, R=hit('R', g)[:, 1].reshape(GX.shape), L=hit('L', mir(g))[:, 1].reshape(GX.shape), mx=mx, my=my, M=hit('M', np.c_[MX.ravel(), MY.ravel()])[:, 1].reshape(MX.shape))
