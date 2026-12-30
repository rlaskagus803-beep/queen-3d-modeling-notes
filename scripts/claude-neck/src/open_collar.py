"""python open_collar.py <name> : open collar with the neck running inside it, as in the earlier parts version.
Source geometry and colour are this trial's own. Units are artwork pixels; h is the artwork row (down)."""
import sys
from common import *
from PIL import Image
dst = OUT / ('surface_' + sys.argv[1])
dst.mkdir()
AX = np.array([414.8, 1.0])          # collar axis before moving
U = load(PUB / 'models/upper.npz')
V, F, UV, NR = U['v'].astype(float), U['f'].astype(int), U['uv'].astype(float), U['normal'].astype(float)
raw = np.asarray(Image.open(PUB / 'textures/upper.png').convert('RGB')).astype('f4')
S = len(raw)


def angle(p):
    return np.arctan2(p[..., 1] - AX[1], p[..., 0] - AX[0])


# 1. opening edge. Front: upper edge of the painted gold band. Sides and back: where the lip starts to stand out.
n = 60
g = np.array([(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)])
W = np.c_[1 - g.sum(1), g]
k = (-V[F][:, :, 2]).min(1) < 285
k &= np.abs(V[F][:, :, 0] - AX[0]).max(1) < 70
P = np.einsum('kb,fbc->fkc', W, V[F[k]]).reshape(-1, 3)
Q = np.einsum('kb,fbc->fkc', W, UV[F[k]]).reshape(-1, 2)
C = raw[(Q[:, 1] * S).astype(int).clip(0, S - 1), (Q[:, 0] * S).astype(int).clip(0, S - 1)]
s = 4
X0, H0 = 378, 212
px, py = ((P[:, 0] - X0) * s).astype(int), ((-P[:, 2] - H0) * s).astype(int)
m = (px >= 0) & (px < 74 * s) & (py >= 0) & (py < 74 * s) & (P[:, 1] < 0)
o = np.argsort(-P[m, 1])
I = np.zeros((74 * s, 74 * s, 3))
D = np.zeros((74 * s, 74 * s))
I[py[m][o], px[m][o]] = C[m][o]
D[py[m][o], px[m][o]] = P[m][o][:, 1]
r_, g_, b_ = I.transpose(2, 0, 1)
gold = (b_ < .72 * r_) & (r_ > 80) & (r_ - b_ > 30) & (g_ > .74 * r_)
# traced on diag/edge.png (12 px per unit): skin to gold line, as offset from the seam and artwork row
mid = 414.3
TR = np.array([[0, 258.3], [1.25, 255.3], [2.9, 251.2], [5, 247], [7.1, 244.1], [9.6, 242.2], [14.6, 239.7], [19.6, 238], [23.75, 236.2], [27.9, 233.8]])
off = np.arange(0, 28, .5)
half = np.interp(off, TR[:, 0], TR[:, 1])
half[3:-1] = np.convolve(np.pad(half, 2, 'edge'), np.ones(5) / 5, 'valid')[3:-1]
y_ = np.array([np.median([D[int((h_ - H0) * s) + 6, int((mid + q * o_ - X0) * s)] for q in (-1, 1)]) for o_, h_ in zip(off, half)])
y_ = np.interp(off, off[::6], y_[::6])
print('front depth', y_[::8].round(1))
tR = np.degrees(np.arctan2(y_ - AX[1], off + mid - AX[0]))
order = np.argsort(tR)
tt, hh = tR[order], half[order]
last_t, last_h = tt[-1], hh[-1]
tab_t = np.r_[tt, np.linspace(last_t + 8, 90, 12)]
tab_h = np.r_[hh, 229.8 + (last_h - 229.8) * (1 - ramp(np.linspace(last_t + 8, 90, 12), last_t - 6, 0))]


def rim(p):
    a = np.degrees(angle(p))
    a = np.where((a > 90) | (a < -90), ((180 - a + 180) % 360) - 180, a)   # fold left onto right
    return np.interp(a, tab_t, tab_h)


# 2. subdivide the triangles the edge passes through, then cut along it
def split(V, UV, NR, F, pick):
    """1 to 4 split. Neighbours, also across UV seams, are divided to match so that no crack opens."""
    key = np.unique(V.round(3), axis=0, return_inverse=True)[1].reshape(-1)
    ek = lambda a, b: (min(key[a], key[b]), max(key[a], key[b]))
    marked = {ek(a, b) for t in F[pick] for a, b in zip(t, np.roll(t, -1))}
    A = [list(V), list(UV), list(NR)]
    mid_, new = {}, []
    touch = np.isin(key[F], np.unique(key[F[pick]])).sum(1) >= 2

    def half_(a, b):
        q = (min(a, b), max(a, b))
        if q not in mid_:
            mid_[q] = len(A[0])
            for L_ in A:
                L_.append((L_[a] + L_[b]) / 2)
        return mid_[q]
    for t in F[touch]:
        e = [half_(a, b) if ek(a, b) in marked else None for a, b in zip(t, np.roll(t, -1))]
        a, b, c = t
        n_ = sum(q is not None for q in e)
        if n_ == 0:
            new.append((a, b, c))
        elif n_ == 3:
            new += [(a, e[0], e[2]), (e[0], b, e[1]), (e[2], e[1], c), tuple(e)]
        else:
            while e[0] is None or (n_ == 2 and e[1] is None):
                a, b, c, e = b, c, a, e[1:] + e[:1]
            if n_ == 1:
                new += [(a, e[0], c), (e[0], b, c)]
            else:
                new += [(e[0], b, e[1]), (a, e[0], e[1]), (a, e[1], c)]
    return (*map(np.array, A), np.vstack([F[~touch], np.array(new)]))


base_faces = len(F)
for lim in (4, 2):
    d = -V[:, 2] - rim(V)
    df = d[F]
    c = V[F].mean(1)
    near = (np.hypot(c[:, 0] - AX[0], c[:, 1] - AX[1]) < 42) & (df.min(1) < lim) & (df.max(1) > -lim)
    e = V[F]
    long = np.linalg.norm(e - np.roll(e, 1, 1), axis=2).max(1) > 1.6
    V, UV, NR, F = split(V, UV, NR, F, near & (long | (lim > 1)))
d = -V[:, 2] - rim(V)
inner = np.hypot(V[:, 0] - AX[0], V[:, 1] - AX[1]) < 60
d = np.where(inner, d, 1)
VV, UU, NN = list(V), list(UV), list(NR)
cache, faces, segs = {}, F[(d[F] >= 0).all(1)].tolist(), []
for tri in F[(d[F] >= 0).any(1) & ~(d[F] >= 0).all(1)]:
    poly, cut = [], []
    for a, b in zip(tri, np.roll(tri, -1)):
        if d[a] >= 0:
            poly.append(a)
        if (d[a] >= 0) != (d[b] >= 0):
            i, j = min(a, b), max(a, b)
            if (i, j) not in cache:
                t = d[i] / (d[i] - d[j])
                cache[i, j] = len(VV)
                VV.append(V[i] + t * (V[j] - V[i])); UU.append(UV[i] + t * (UV[j] - UV[i])); NN.append(NR[i] + t * (NR[j] - NR[i]))
            poly.append(cache[i, j]); cut.append(cache[i, j])
    faces += [[poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1)]
    segs.append(cut)
V, UV, NR, F = np.array(VV), np.array(UU), np.array(NN), np.array(faces)
# drop scraps of the stump that are no longer joined to the body
key = np.unique(V.round(3), axis=0, return_inverse=True)[1].reshape(-1)
lab = np.arange(key.max() + 1)
KF = key[F]
while True:
    q = lab[KF].min(1)
    new = lab.copy()
    np.minimum.at(new, KF.ravel(), np.repeat(q, 3))
    new = new[new]
    if (new == lab).all():
        break
    lab = new
ids, cnt = np.unique(lab[KF[:, 0]], return_counts=True)
print('pieces', dict(zip(ids.tolist(), cnt.tolist())))
F0 = F
F = F[lab[KF[:, 0]] == ids[cnt.argmax()]]
# boundary loop of the opening, ordered
from collections import defaultdict
adj = defaultdict(set)
pos = {}
alive = set(F.ravel().tolist())
for s_ in segs:
    if len(s_) == 2 and s_[0] in alive and s_[1] in alive:
        a, b = (tuple(V[i].round(3)) for i in s_)
        if a != b:
            adj[a].add(b); adj[b].add(a)
start = max(adj, key=lambda p: -p[2] if p[1] < 0 else -999)
loops, seen = [], set()
for st in list(adj):
    if st in seen:
        continue
    lp, p, prev = [st], st, None
    seen.add(st)
    while True:
        nx = [q for q in adj[p] if q not in seen]
        if not nx:
            break
        p = nx[0]
        seen.add(p); lp.append(p)
    loops.append(np.array(lp))
loops.sort(key=len, reverse=True)
print('loops', [len(q) for q in loops], 'closed', np.linalg.norm(loops[0][0] - loops[0][-1]).round(2), 'degree', np.bincount([len(q) for q in adj.values()]))
loop = loops[0]


# 3. move the collar to the artwork: rim row 216.8, V 241.5, lower tip of the gold strip 282; width 0.9; centre 420.5
XS = np.array([200., 232., 259., 284., 302., 600.])
YS = np.array([200 - 14.6, 216.8, 241.5, 282., 302., 600.])
sl = np.diff(YS) / np.diff(XS)
T_ = np.r_[sl[0], [2 * a * b / (a + b) for a, b in zip(sl[:-1], sl[1:])], sl[-1]]


def rows(h):
    i = np.clip(np.searchsorted(XS, h) - 1, 0, len(XS) - 2)
    w = XS[i + 1] - XS[i]
    t = (h - XS[i]) / w
    return (YS[i] * (1 + 2 * t) * (1 - t) ** 2 + w * T_[i] * t * (1 - t) ** 2 + YS[i + 1] * t * t * (3 - 2 * t) + w * T_[i + 1] * t * t * (t - 1))


def move(p):
    x, y, h = p[:, 0], p[:, 1], -p[:, 2]
    near = ramp(np.hypot(x - 414.6, .6 * y), 105, 62)
    sc = 1 - .10 * ramp(h, 288, 250) * near
    dx = 5.9 * ramp(h, 350, 256) * near
    return np.c_[414.6 + (x - 414.6) * sc + dx, y, -(h + (rows(h) - h) * near)]


def turn(p, nr):
    nr = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
    a = np.where(np.abs(nr[:, 2:]) < .8, [[0, 0, 1.]], [[1., 0, 0]])
    t1 = np.cross(a, nr); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(nr, t1)
    q = move(p)
    m = np.cross(move(p + t1 * .5) - q, move(p + t2 * .5) - q)
    return q, m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


V2, N2 = turn(V, NR)
use, inv = np.unique(F, return_inverse=True)
np.savez(dst / 'upper.npz', v=V2[use], f=inv.reshape(-1, 3), uv=UV[use], normal=N2[use])
print('upper faces', base_faces, '->', len(F), 'largest move', np.abs(V2[use] - V[use]).max(0).round(1))

# 4. edge braid and lining, following the cut edge
loop = move(loop)
seg = np.linalg.norm(np.roll(loop, -1, 0) - loop, axis=1)
at = np.r_[0, np.cumsum(seg)]
M = 176
tip = at[:-1][np.argmax(-loop[:, 2] - 1e3 * (loop[:, 1] > 0))]
pts = np.stack([np.interp((tip + np.arange(M) * at[-1] / M) % at[-1], at, np.r_[loop[:, i], loop[0, i]]) for i in range(3)], 1)
sm = pts.copy()
for _ in range(40):
    sm = .5 * sm + .25 * (np.roll(sm, 1, 0) + np.roll(sm, -1, 0))
w = ramp(np.minimum(np.arange(M), M - np.arange(M)), 1, 5)[:, None]
pts = pts * (1 - w) + sm * w
tan = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
tan[0] = [tan[0][0], 0, 0] if abs(tan[0][0]) > 1e-3 else [1, 0, 0]
out = np.c_[pts[:, :2] - [420.5, 0.], np.zeros(M)]
out /= np.linalg.norm(out, axis=1, keepdims=True)
tan -= (tan * out).sum(1)[:, None] * out
tan /= np.linalg.norm(tan, axis=1, keepdims=True)
up = np.cross(tan, out)
up *= np.sign(up[M // 2, 2])
prof = [(.35, -1.5), (1.15, -.9), (1.45, .0), (1.05, .95), (.1, 1.35), (-1.0, 1.0), (-1.7, .0), (-1.9, -1.6), (-2.3, -4.), (-2.6, -7.5)]
tint = [0, .10, .2, .3, .4, .5, .6, .70, .85, 1.]
band = np.array([[96, 52, 14], [190, 134, 56], [236, 190, 104], [246, 210, 136], [236, 190, 104], [190, 134, 56], [128, 78, 26], [74, 44, 16], [24, 16, 16], [14, 10, 11]], float)
A = np.stack([pts + out * a + up * b for a, b in prof], 0)
A = np.concatenate([A, A[:, :1]], 1)
R_ = len(prof)
idx = np.arange(R_ * (M + 1)).reshape(R_, M + 1)
a, b, c, e = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
f = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, e], 1)])
v = A.reshape(-1, 3)
fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
nr = np.zeros_like(v)
for i in range(3):
    np.add.at(nr, f[:, i], fn)
nr = nr.reshape(R_, M + 1, 3)
nr[:, 0] += nr[:, -1]; nr[:, -1] = nr[:, 0]
if (nr[2, :-1] * out).sum() < 0:
    f, nr = f[:, ::-1], -nr
nr = nr.reshape(-1, 3)
nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
uv = np.stack([np.tile(np.arange(M + 1) / M, R_), np.repeat(np.array(tint) * .98 + .01, M + 1)], 1)
np.savez(dst / 'trim.npz', v=v, f=f, uv=uv, normal=nr)
yy = np.linspace(0, 1, 256)
strip = np.stack([np.interp(yy, tint, band[:, i]) for i in range(3)], 1)
Image.fromarray(np.repeat(strip[:, None], 16, 1).round().astype('u1')).save(dst / 'trim.png')
print('trim faces', len(f), 'rows', (-pts[:, 2]).min().round(1), (-pts[:, 2]).max().round(1), 'x', pts[:, 0].min().round(1), pts[:, 0].max().round(1))

# 5. collar colour from the first bake, where the gold line is still whole. Artwork palettes of page 35.
im = np.asarray(Image.open(REF / 'surface_G/upper.png').convert('RGB')).astype('f4').copy()
O = load(PUB / 'models/upper.npz')
oV, oF, oU = O['v'], O['f'], O['uv']
zone = np.zeros((S, S), 'f4')
gzone = np.zeros((S, S), 'f4')
lip = np.full((S, S), 99., 'f4')
plk = np.zeros((S, S), 'f4')
ring = np.zeros((S, S), 'f4')
side = np.zeros((S, S), 'f4')
hF = -oV[oF][:, :, 2]
for t in np.where((hF.min(1) < 352) & (np.abs(oV[oF][:, :, 0] - 414.6).min(1) < 78))[0]:
    q = oU[oF[t]] * S - .5
    lo, hi = np.floor(q.min(0) - 2).astype(int).clip(0, S - 1), np.ceil(q.max(0) + 2).astype(int).clip(0, S - 1)
    X, Y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    a, b, c = q
    det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(det) < 1e-9:
        continue
    l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / det
    l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / det
    l = np.stack([l1, l2, 1 - l1 - l2], -1)
    ok = l.min(-1) > -.35
    p = l @ oV[oF[t]]
    x, y, h = p[..., 0], p[..., 1], -p[..., 2]
    fade = ramp(h, 352, 338) * ramp(np.abs(x - 414.6), 78, 70)
    edge_h = rim(p)
    lipband = ramp(h - edge_h, 9, 7.2) * (np.hypot(x - AX[0], y - AX[1]) < 42) * (h < 262)
    strip_ = ramp(np.abs(x - 414.6), 7.5, 6) * (y < -15) * (h > 240) * ramp(h, 291, 288)
    Y0, X0_ = Y[ok], X[ok]
    zone[Y0, X0_] = np.maximum(zone[Y0, X0_], fade[ok])
    near_ = (np.hypot(x - AX[0], y - AX[1]) < 42) & (h < 262)
    lip[Y0, X0_] = np.minimum(lip[Y0, X0_], np.where(near_, h - edge_h, 99)[ok])
    plk[Y0, X0_] = np.maximum(plk[Y0, X0_], (ramp(np.abs(x - 414.3), 5.4, 4.6) * (y < -15) * (h > 246) * ramp(h, 288, 286))[ok])
    ring[Y0, X0_] = np.maximum(ring[Y0, X0_], ((np.hypot(x - AX[0], y - AX[1]) < 44) * ramp(h, 272, 262))[ok])
    side[Y0, X0_] = np.maximum(side[Y0, X0_], np.maximum(ramp(np.abs(x - 414.6), 24, 29), ramp(y, -14, -6))[ok])
    gzone[Y0, X0_] = np.maximum(gzone[Y0, X0_], np.maximum(lipband, strip_)[ok])
r_, g_, b_ = raw.transpose(2, 0, 1)
lum = .3 * r_ + .55 * g_ + .15 * b_
sat = (raw.max(2) - raw.min(2)) / np.maximum(raw.max(2), 1)
is_gold = np.maximum(ramp(sat, .20, .30) * ramp(r_, 48, 75), ramp(lum, 150, 175) * np.maximum(plk, (np.abs(lip) < 6))) * gzone
is_leather = ramp(sat, .20, .13) * ramp(lum, 205, 180) * zone * (1 - is_gold)
pal = {'gold': [[52, 26, 6], [128, 78, 26], [190, 134, 56], [236, 190, 104], [255, 240, 192]], 'black': [[6, 3, 3], [22, 14, 14], [46, 34, 35], [96, 74, 76], [205, 188, 190]]}


def recolour(mask, name, keep, amount):
    b = mask > .5
    q = np.percentile(lum[b], [1, 12, 50, 88, 99.5])
    print(name, int(b.sum()), q.round())
    p = np.array(pal[name], float)
    new = np.stack([np.interp(lum, q, p[:, i]) for i in range(3)], -1)
    ref = np.stack([np.interp(lum, np.arange(256), np.interp(np.arange(256), *(lambda B: (B[0], B[1]))(mean(b, i)))) for i in range(3)], -1)
    new = new + keep * (raw - ref)
    a = (mask * amount)[..., None]
    im[:] = im * (1 - a) + new * a


def mean(b, i):
    bins = np.clip(lum[b].astype(int), 0, 255)
    n_ = np.bincount(bins, minlength=256)
    s_ = np.bincount(bins, raw[..., i][b], 256)
    ok = n_ > 0
    return np.arange(256)[ok], (s_[ok] / n_[ok])


recolour(is_leather, 'black', .5, 1.)
recolour(is_gold, 'gold', .4, 1.)
# unbaked side of the collar: lift dead black to the dark leather tone, and carry the gold band round
dark = ring * side * is_leather * ramp(lum, 40, 12)
im[:] = im * (1 - dark[..., None]) + np.array([24., 16., 17.]) * dark[..., None]
bandw = ramp(lip, 5.6, 4.6) * (lip > -8) * (1 - is_gold) * side
prof_ = np.stack([np.interp(lip, [0, 1.2, 2.6, 4.2, 5.4], c_) for c_ in ([128, 214, 190, 150, 60], [78, 160, 134, 96, 32], [26, 76, 56, 34, 10])], -1)
im[:] = im * (1 - bandw[..., None]) + prof_ * bandw[..., None]
Image.fromarray(im.clip(0, 255).round().astype('u1')).save(dst / 'upper.png', compress_level=3)

# 6. head and page 31 neck. Neck darkens downward as in the parts version file.
B = load(REF / 'surface_B/models/head.npz')
# neck width of the artwork is 44 (399 to 443). The page 31 tube is 38 because it was fitted to another head.
WX, WY = 1.15, 1.06
hv, hn = B['v'].astype(float), B['normal'].astype(float)
h = -hv[:, 2]
c = np.array([422.6, -5.5])
rel = hv[:, :2] - c
kr = np.interp(h, [213, 221, 232], [.9, .99, 1.03])
rad = np.hypot(rel[:, 0] / (19 * WX * kr), rel[:, 1] / (17 * WY * kr))
w_ = ramp(h, 203, 210) * ramp(hv[:, 1], -30, -22)        # leaves the chin and jaw line alone
hv[:, :2] = c + rel * (1 + (np.minimum(1, .95 / np.maximum(rad, 1e-6)) - 1) * w_)[:, None]
print('head neck stub moved', int((w_ * (rad > .95) > .01).sum()), 'points, up to', np.abs(hv - B['v']).max().round(1))
np.savez(dst / 'head.npz', v=hv, f=B['f'], uv=B['uv'], normal=hn)
A_ = load(OUT / 'surface_A/neck.npz')
t = np.repeat([.02, .2, .45, .75, .97], 25)
A_['uv'] = np.c_[A_['uv'][:, 0], t]
# our jaw sits further forward than the head neck, so the page 31 tube would show its open top.
# One extra ring carries it up into the jaw. The five page 31 rings are unchanged.
A_['v'][:, 0] = 422.6 + (A_['v'][:, 0] - 422.6) * WX
A_['v'][:, 1] = -5.5 + (A_['v'][:, 1] + 5.5) * WY
q = {k: A_[k][:25].copy() for k in ('v', 'uv', 'normal')}
q['v'][:, 2] = -202.
f_ = A_['f'] + 25
i = np.arange(24)
f_ = np.vstack([np.stack([i + 25, i + 26, i + 1], 1), np.stack([i + 25, i + 1, i], 1), f_])
# colour starts from the jaw underside at the same bearing, then passes into the page 31 neck colour
tn = [0, .25, .4, .55, .78, 1.]
nv = np.vstack([q['v'], A_['v']])
np.savez(dst / 'neck.npz', v=nv, f=f_, uv=np.stack([np.tile(np.arange(25) / 24, 6), np.repeat(tn, 25)], 1), normal=np.vstack([q['normal'], A_['normal']]))
col = np.asarray(Image.open(OUT / 'surface_A/neck.png'))[0, 0].astype(float)
tex = np.asarray(Image.open(REF / 'surface_G/head.png').convert('RGB')).astype(float)
Sh = len(tex)
hf = B['f']
Wk = np.array([(i / 6, j / 6) for i in range(7) for j in range(7 - i)]); Wk = np.c_[1 - Wk.sum(1), Wk]
hp = np.einsum('kb,fbc->fkc', Wk, hv[hf]).reshape(-1, 3)
hq = np.einsum('kb,fbc->fkc', Wk, B['uv'][hf]).reshape(-1, 2)
rr = np.hypot((hp[:, 0] - 422.6) / (19 * WX * .9), (hp[:, 1] + 5.5) / (17 * WY * .9))
ok = (rr > .97) & (rr < 1.2) & (-hp[:, 2] > 196) & (-hp[:, 2] < 214)
aa = np.arctan2((hp[ok, 1] + 5.5) / 17, (hp[ok, 0] - 422.6) / 19) % (2 * np.pi)
cc = tex[(hq[ok, 1] * Sh).astype(int).clip(0, Sh - 1), (hq[ok, 0] * Sh).astype(int).clip(0, Sh - 1)]
ring_c = []
for u_ in np.arange(64) / 64 * 2 * np.pi:
    m_ = np.abs((aa - u_ + np.pi) % (2 * np.pi) - np.pi) < .14
    ring_c.append(np.median(cc[m_], 0) if m_.sum() > 5 else col)
ring_c = np.array(ring_c)
for _ in range(4):
    ring_c = .5 * ring_c + .25 * (np.roll(ring_c, 1, 0) + np.roll(ring_c, -1, 0))
print('jaw colour front, side, back', ring_c[48].round(), ring_c[0].round(), ring_c[16].round())
yy = np.linspace(0, 1, 256)
shade = 1.02 - .42 * np.interp(yy, tn, [0, .02, .2, .45, .75, .97]) ** 1.3
base = (col * shade[:, None])[:, None]
mix = ramp(yy, .10, .5)[:, None, None]
Image.fromarray((ring_c[None] * (1 - mix) + base * mix).clip(0, 255).round().astype('u1')).save(dst / 'neck.png')
