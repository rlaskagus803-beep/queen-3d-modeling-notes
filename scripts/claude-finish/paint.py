"""python paint.py <tmp dir with K and J dumps> <out dir>
Texture finishing for Queen K. [DOC] = 72p document, p.33/35 values. [EXTRA] = separate correction."""
import sys, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageDraw
from scipy import ndimage as N
T, OUT = Path(sys.argv[1]), Path(sys.argv[2])

BLOND = [(98, 44, 14), (158, 84, 38), (224, 156, 116), (252, 206, 180), (255, 240, 226)]
PINK = [(120, 34, 58), (176, 68, 98), (238, 147, 185), (254, 208, 233), (255, 240, 250)]
SKIN_U = [(150, 78, 66), (226, 158, 150), (250, 198, 196), (255, 221, 220), (255, 244, 242)]
SKIN_L = [(120, 62, 56), (186, 120, 114), (228, 168, 162), (248, 206, 203), (255, 234, 231)]
LEATHER = [(6, 3, 3), (22, 14, 14), (46, 34, 35), (96, 74, 76), (205, 188, 190)]
GOLD = [(52, 26, 6), (128, 78, 26), (190, 134, 56), (236, 190, 104), (255, 240, 192)]
RED_S = [(34, 4, 4), (76, 11, 10), (142, 24, 27), (190, 40, 46), (242, 130, 136)]
RED_C = [(26, 6, 6), (58, 12, 12), (116, 24, 27), (168, 42, 48), (226, 118, 124)]


def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lum(c):
    return c @ np.array([.3, .55, .15], 'f4')


def geo(k, d='K'):
    return np.load(T / d / (k + '.npz'))


def tex(k, d='K'):
    return np.asarray(Image.open(T / d / (k + '.png')).convert('RGB')).astype('f4')


def cover(k, shape):
    h, w = shape
    im = Image.new('L', (w, h))
    dr = ImageDraw.Draw(im)
    uv = geo(k)['uv'] * [w, -h] + [0, h]
    for t in uv:
        dr.polygon([tuple(p) for p in t], fill=1)
    return np.asarray(im) > 0


def raster(k, h, w):
    """position and normal of every texel"""
    g = geo(k)
    P, Q = g['v'][g['f']], g['n']
    uv = g['uv'] * [w, -h] + [-.5, h - .5]
    pos = np.zeros((h, w, 3), 'f4')
    nrm = np.zeros((h, w, 3), 'f4')
    cov = np.zeros((h, w), bool)
    for t, p, q in zip(uv, P, Q):
        x0, y0 = np.maximum(np.floor(t.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(t.max(0)).astype(int) + 1, [w, h])
        if x1 <= x0 or y1 <= y0:
            continue
        a, b, c = t
        D = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(D) < 1e-9:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        u = ((xx - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (yy - a[1])) / D
        v = ((b[0] - a[0]) * (yy - a[1]) - (xx - a[0]) * (b[1] - a[1])) / D
        m = (u > -.02) & (v > -.02) & (u + v < 1.02)
        if not m.any():                                      # smaller than a texel: keep its centre
            i, j = np.clip(np.round(t.mean(0)).astype(int), 0, [w - 1, h - 1])
            pos[j, i], nrm[j, i], cov[j, i] = p.mean(0), q.mean(0), True
            continue
        W = np.stack([1 - u - v, u, v], -1)[m]
        pos[y0:y1, x0:x1][m] = W @ p
        nrm[y0:y1, x0:x1][m] = W @ q
        cov[y0:y1, x0:x1] |= m
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    return pos, nrm, cov


def fill(c, cov):
    i = N.distance_transform_edt(~cov, return_distances=False, return_indices=True)
    return c[i[0], i[1]]


def ladder(t, stops, at):
    s = np.array(stops, 'f4')
    return np.stack([np.interp(t, at, s[:, j]) for j in range(3)], -1).astype('f4')


def grade(c, w, cov, stops, keep, strength):
    """[DOC p.35] brightness percentiles 1/12/50/88/99.5 mapped onto five colours"""
    L = lum(c)
    pick = cov & (w > .5)
    if pick.sum() < 500:
        return c
    s, l = c[pick], L[pick]
    at = np.maximum.accumulate(np.percentile(l, [1, 12, 50, 88, 99.5]) + np.arange(5) * .01)
    b = np.clip(l.astype(int), 0, 255)
    n = np.bincount(b, minlength=256)
    n1 = N.gaussian_filter1d(n.astype(float), 3) + 1e-6
    mean = np.stack([N.gaussian_filter1d(np.bincount(b, s[:, j], 256), 3) / n1 for j in range(3)], 1)
    m = np.stack([np.interp(L, np.arange(256), mean[:, j]) for j in range(3)], -1)
    o = ladder(L, stops, at) + keep * (c - m)
    a = (w * strength)[..., None]
    return np.clip(c * (1 - a) + o * a, 0, 255).astype('f4')


def picks(c, skin=(.56, .66)):
    """[DOC p.35] material selection"""
    R, G, B = np.moveaxis(c, -1, 0)
    r = np.maximum(R, 1)
    ch = c.max(-1) - c.min(-1)
    sk = ss(G / r, *skin) * ss(B / r, .55, .64) * ss(R, 120, 160) * ss(R - B, 6, 18)
    le = (1 - ss(ch, 26, 50)) * (1 - ss(lum(c), 165, 205)) * (1 - sk)
    go = ss(G / r, .60, .68) * ss(ch, 38, 60) * (1 - ss(B / r, .62, .72)) * (1 - sk) * (G / r < .94)
    re = (1 - ss(G / r, .32, .42)) * ss(ch, 34, 58)
    return sk, le, go, re


def save(c, name):
    Image.fromarray(np.clip(c + .5, 0, 255).astype('u1')).save(OUT / (name + '.png'))
    return name


def noise(x, seed):
    g = N.gaussian_filter1d(np.random.default_rng(seed).normal(size=4096), 1.2, mode='wrap')
    g /= g.std()
    return np.interp(x % 4096, np.arange(4096), g)


# ---- one skin tone shared by face, throat and the top of the chest [EXTRA]
def skin(p, n):
    x, y, z = np.moveaxis(p, -1, 0)
    t = .5 + .5 * (n @ np.array([-.18, -.80, .57], 'f4'))
    c = ladder(t, [(196, 126, 118), (232, 170, 163), (250, 203, 199), (254, 217, 214), (255, 226, 223)], [0, .3, .6, .82, 1])
    under = ss(-z, 203, 210) * (1 - ss(-z, 222, 262)) * ss(-n[..., 1], -.6, .2)
    jaw = ss(-n[..., 2], .25, .75) * ss(-z, 192, 206)
    s = np.clip(np.maximum(.62 * under, .55 * jaw), 0, 1)[..., None]
    return c * (1 - s) + np.array([224, 154, 146], 'f4') * s


def do_head():
    c = tex('head')
    p, n, cov = raster('head', *c.shape[:2])
    x, y, z = np.moveaxis(p, -1, 0)
    front = ss(-n[..., 1], .05, .3)
    s = skin(p, n)
    for cx in (386, 456):                                   # blush, positions read from the original art
        b = np.exp(-((x - cx) / 14) ** 2 - ((z + 166) / 7.5) ** 2) * front * .55
        s = s * (1 - b[..., None]) + np.array([252, 160, 170], 'f4') * b[..., None]
    b = ss(z, -112, -96) * front * .6                       # shade below the hair line
    s = s * (1 - b[..., None]) + np.array([226, 160, 146], 'f4') * b[..., None]
    # features stay from the K texture, inside soft windows only
    def box(cx, cz, rx, rz, soft=.3):
        return 1 - ss(np.maximum(abs(x - cx) / rx, abs(z - cz) / rz), 1 - soft, 1)
    o = s.copy()
    L, Ls = lum(c), lum(s)
    eye = np.maximum(box(395.5, -145, 22.5, 21, .15), box(449, -143.5, 22.5, 21, .15)) * front
    R, G, B = np.moveaxis(c, -1, 0)
    ink = np.maximum.reduce([1 - ss(L, 120, 172), ss(R - B, 75, 120) * ss(G - B, 30, 60),
                             ss(np.minimum(G, B), 192, 214)])
    ink = ink * eye
    ink = N.gaussian_filter(np.clip(ink * 1.25, 0, 1), .8)
    o = o * (1 - ink[..., None]) + c * ink[..., None]
    base = N.gaussian_filter(L, 22)
    d = np.clip((base - L) / 45, 0, 1)
    # the right brow is mirrored: a stray hair line is baked over the left one
    X, Z = (x - 422) * 4, (-z - 110) * 4
    m = cov & (X > 0) & (X < 159) & (Z > 0) & (Z < 119) & (front > .5)
    acc, cnt = np.zeros((120, 160)), np.zeros((120, 160))
    q = d * box(449, -125.5, 21, 7)
    np.add.at(acc, (Z[m].astype(int), X[m].astype(int)), q[m])
    np.add.at(cnt, (Z[m].astype(int), X[m].astype(int)), 1)
    M = N.gaussian_filter(acc, 1) / np.maximum(N.gaussian_filter(cnt, 1), 1e-3)
    lid = np.maximum(np.exp(-((x - 395) / 13) ** 2 - ((z + 133) / 4) ** 2), np.exp(-((x - 449) / 13) ** 2 - ((z + 132) / 4) ** 2)) * front * .4 * (1 - ink)
    o = o * (1 - lid[..., None]) + np.array([236, 150, 146], 'f4') * lid[..., None]
    fold = .8 * d * np.maximum(box(395, -133.5, 19, 5), box(449, -132.5, 19, 5)) * front * (1 - ink)
    o = o * (1 - fold[..., None]) + np.array([176, 98, 88], 'f4') * fold[..., None]
    brow = np.clip(1.25 * N.map_coordinates(M, [Z + np.where(X < 0, -4, 0), abs(X)], order=1, cval=0), 0, 1) * front
    o = o * (1 - brow[..., None]) + np.array([172, 98, 62], 'f4') * brow[..., None]
    # mouth line redrawn at the place and width of the K texture
    q = np.clip(abs(x - 423) / 13.2, 0, 1.3)
    lip = (1 - ss(abs(z + 186 - 3.1 * q ** 2), .35, .85)) * (1 - ss(q, .95, 1.04)) * front
    o = o * (1 - lip[..., None]) + np.array([158, 58, 62], 'f4') * lip[..., None]
    g = np.exp(-((x - 423) / 6) ** 2 - ((z + 189) / 1.6) ** 2) * front * .35
    o = o * (1 - g[..., None]) + np.array([255, 190, 190], 'f4') * g[..., None]
    return save(fill(o, cov), 'head')


def collar(p, n, c):
    """[EXTRA] repaint of the broken collar edge. Height follows the original art (top about 217, V tip about 242)."""
    x, y, z = np.moveaxis(p, -1, 0)
    x0 = 414.8
    s = np.clip(abs(x - x0) / 27, 0, 1)
    f = ss(-(y + 3), -4, 4)
    e = -217 - 25 * (1 - s) ** 2.2 * f
    slope = 1 + 1.4 * (1 - s) * f
    dist = (e - z) / slope                                  # below the edge is positive
    lit = .5 + .5 * (n @ np.array([-.3, -.6, .74], 'f4'))
    cloth = ladder(lit, [(10, 7, 8), (24, 17, 19), (44, 34, 36), (66, 54, 57), (92, 78, 82)], [0, .35, .6, .85, 1])
    dx = abs(x - x0)
    low = -289 - .345 * dx                                  # lower hem of the halter
    side = -262 + (46 - dx) * 1.27                          # outer hem
    k = 1 - (ss(z - low, 1.5, 4) * ss(side - z, 2, 5) * ss(-(y - 14), 0, 6) * (dx < 90))
    k = np.where(-z < 256, 0, np.maximum(k, 0))[..., None]
    # leftovers of the old ragged hem just outside the halter go back to skin
    rim = ((y < 14) | (z > -292)) & (dx < 108) & (z < -256) & (k[..., 0] > .5) & (np.where(y < 14, np.minimum(z - low, side - z), 0) > -13) & (abs(x - x0) > 3)
    old = ss(np.linalg.norm(c - skin(p, n), axis=-1), 25, 60) * rim
    c = c * (1 - old[..., None]) + skin(p, n) * old[..., None]
    out = np.where((dist > 0)[..., None], cloth * (1 - k) + c * k, np.where((-z > 250)[..., None], c, skin(p, n)))
    # gold cord along the edge and down the centre
    bar = np.where((z < e) & (z > -287) & (y < -5), abs(x - x0) - 1.2, 99)
    t = np.minimum(abs(dist - 1.3), bar + 0.0)
    a = 1 - ss(t, 1.0, 1.7)
    g = ladder(1 - np.clip(t / 1.5, 0, 1) * .8 + .15 * (lit - .5), GOLD, [0, .2, .5, .85, 1])
    sh = (1 - ss(t, 1.4, 3.4)) * (dist > 0) * .5
    out = out * (1 - sh[..., None])
    return out * (1 - a[..., None]) + g * a[..., None]


def despeckle(p, c, cov, *ws):
    """[EXTRA] a texel whose material disagrees with its 3D neighbourhood takes the neighbours' material and colour"""
    z = p[..., 2]
    zone = cov & (z > -425) & (z < -262)
    lab = np.argmax(np.stack([np.maximum(w, 1e-3) for w in ws] + [np.full(z.shape, .4, 'f4')]), 0)
    q = ((p[zone] - [250, -145, -430]) / 2).astype(int)
    dim = (170, 110, 90)
    q = np.clip(q, 0, np.array(dim) - 1)
    ix = np.ravel_multi_index(q.T, dim)
    l, col = lab[zone], c[zone]
    fr, me = [], []
    for j in range(4):
        w = (l == j).astype(float)
        a = N.gaussian_filter(np.bincount(ix, w, np.prod(dim)).reshape(dim), 1.5)
        fr.append(a.ravel()[ix])
        me.append(np.stack([N.gaussian_filter(np.bincount(ix, w * col[:, t], np.prod(dim)).reshape(dim), 1.5).ravel()[ix] for t in range(3)], 1) / np.maximum(fr[-1], 1e-4)[:, None])
    fr = np.stack(fr)
    fr /= fr.sum(0) + 1e-9
    best = np.argmax(fr[:3], 0)
    swap = (l != best) & (fr[best, np.arange(len(l))] > .52)
    c = c.copy()
    col = col.copy()
    col[swap] = np.stack(me)[best[swap], np.where(swap)[0]]
    c[zone] = col
    out = []
    for j, w in enumerate(ws):
        w = w.copy()
        v = w[zone]
        v[swap] = best[swap] == j
        w[zone] = v
        out.append(w)
    return (c, *out)


def rank_red(o, w, name):
    """[DOC p.33 item 8] second pass for red cloth: brightness ranks of our front view take the original's colours, 26 bins"""
    f = T / 'red_view.npz'
    if not f.exists():
        return o
    t = np.load(f)
    L = lum(o)
    q = np.stack([np.interp(L, t[name + '_l'], t[name + '_c'][:, j]) for j in range(3)], -1)
    a = w[..., None]
    return o * (1 - a) + q * a


def bust_edge(p, n, o):
    """[EXTRA] outer ends of the red bust trim were speckled: red band, cloth below, skin above, by position"""
    x, y, z = np.moveaxis(p, -1, 0)
    dx = abs(x - 415)
    mid = np.interp(dx, [0, 22, 50, 78, 104, 122, 135], [-418, -398, -375, -367.5, -366, -367, -369])
    w = ss(dx, 66, 80) * ss(-y, 15, 30) * (z > -432) * ss(mid + 19 - z, 0, 8)
    lit = .5 + .5 * (n @ np.array([-.3, -.6, .74], 'f4'))
    d = z - mid
    red = ladder(lit + .12 * np.exp(-((d - 1) / 2.5) ** 2), RED_S, [0, .3, .62, .9, 1.15])
    cl = ladder(lit, [(10, 7, 8), (22, 16, 18), (40, 31, 33), (62, 50, 53), (100, 84, 88)], [0, .35, .6, .85, 1])
    a = ss(d, -10.2, -9.2)[..., None]
    b = ss(d, 9, 10)[..., None]
    q = (cl * (1 - a) + red * a) * (1 - b) + skin(p, n) * b
    w = (w * np.where(d < -10, ss(dx, 84, 104) * ss(d, -62, -40), 1))[..., None]
    return o * (1 - w) + q * w


def do_upper():
    c = tex('upper')
    p, n, cov = raster('upper', *c.shape[:2])
    z = p[..., 2]
    sk, le, go, re = picks(c, (.50, .60))
    ch = c.max(-1) - c.min(-1)
    sk = sk * ss(c[..., 0], 170, 208)
    le = (1 - ss(ch, 48, 82)) * (1 - ss(lum(c), 175, 215)) * (1 - sk) * ss(c[..., 1] / np.maximum(c[..., 0], 1), .5, .62)
    le = np.maximum(le, (lum(c) < 40) * (ch < 40))
    c, sk, le, re = despeckle(p, c, cov, sk, le, re)
    blur = N.gaussian_filter(sk, 14)
    go = go * (1 - ss(blur, .2, .4))
    o = grade(c, sk, cov, SKIN_U, .6, .85)
    o = grade(o, le, cov, LEATHER, .5, .8)
    o = grade(o, go, cov, GOLD, .4, .9)
    o = grade(o, re, cov, RED_S, .35, 1)
    side = (sk * np.maximum(ss(n[..., 1], -.8, -.5), ss(abs(p[..., 0] - 415), 62, 100)) * ss(z, -375, -315))[..., None]
    o = o * (1 - side) + skin(p, n) * side
    o = bust_edge(p, n, o)
    m = (z > -336) & cov
    q = collar(p, n, o)
    o[m] = q[m]
    return save(fill(o, cov), 'upper')


def do_throat():
    p, n, cov = raster('Continuous_throat', 1664, 1664)
    o = collar(p, n, skin(p, n))
    return save(fill(o, cov), 'throat')


def do_hair(k):
    c = tex(k)
    cov = cover(k, c.shape[:2])
    R, G, B = np.moveaxis(c, -1, 0)
    pk = ss(B - G, -12, 12) if k == 'backhair' else np.zeros_like(R)
    o = grade(c, 1 - pk, cov, BLOND, .25, 1)
    if k == 'backhair':
        a = grade(c, pk, cov, PINK, .5, .9)
        o = np.where((pk > .5)[..., None], a, o) if False else o * (1 - pk[..., None]) + a * pk[..., None]
    if k == 'fringe':                                        # [EXTRA] grey flecks
        o = fill(o, cov)
        big = N.minimum_filter(N.maximum_filter(o, (21, 21, 1)), (21, 21, 1))
        a = .75 * ss(lum(big) - lum(o), 8, 30)[..., None]
        o = o * (1 - a) + N.gaussian_filter(big, (3, 3, 0)) * a
    if k == 'backhair':                                      # [EXTRA] smeared side panels get vertical strands
        p, n, cv = raster(k, *c.shape[:2])
        x, y, z = np.moveaxis(p, -1, 0)
        t = .56 + .30 * (n @ np.array([-.1, -.45, .8], 'f4')) + .09 * noise(y * 1.3 + .22 * z, 3) + .05 * noise(y * 4 + .5 * z, 4)
        w = (ss(abs(n[..., 0]), .5, .78) * ss(z, -300, -255) * (1 - pk) * cv * .85)[..., None]
        o = fill(o * (1 - w) + ladder(t, BLOND, [.05, .28, .52, .78, 1.05]) * w, cv)
    return save(o, k)


def do_code_hair(k):
    """[DOC p.32] curl and bun shading formulas, colours from the p.35 table"""
    if k.startswith('curl'):
        p, n, cov = raster(k, 2048, 1024)
        v, u = np.mgrid[:2048, :1024] / [[[2048]], [[1024]]]
        t = .54 + .30 * (n @ np.array([-.22, -.72, .66], 'f4'))
        for q, (a, f) in enumerate(((.085, 40), (.06, 110), (.028, 260))):
            t = t + a * noise(u * f, q + 5)
        turn = np.degrees(np.arctan2(-n[..., 1], n[..., 0] * (1 if k == 'curl_1' else -1)))
        t = t + .30 * np.exp(-((turn - 72) / 16) ** 2) + .14 * np.exp(-((turn - 128) / 14) ** 2)
        w = ss(-p[..., 2], 238, 272)[..., None]
    else:
        p, n, cov = raster(k, 2080, 2080)
        q = p - p[cov].mean(0)
        t = .63 + .34 * (n @ np.array([-.25, -.62, .74], 'f4'))
        th = np.arctan2(q[..., 2], q[..., 0])
        r = np.hypot(q[..., 0], q[..., 2])
        yb = np.clip(((p[..., 1] - p[cov][:, 1].min()) / np.ptp(p[cov][:, 1]) * 24).astype(int), 0, 23)
        tb = ((th + np.pi) / (2 * np.pi) * 24).astype(int) % 24
        idx = yb * 24 + tb
        hi = np.zeros(576)
        np.maximum.at(hi, idx[cov], r[cov])
        hi = N.maximum_filter(hi.reshape(24, 24), (1, 3), mode='wrap')
        hi = N.gaussian_filter(hi, (1, 1), mode=('nearest', 'wrap'))
        yf = (p[..., 1] - p[cov][:, 1].min()) / np.ptp(p[cov][:, 1]) * 24 - .5
        hi = N.map_coordinates(hi, [np.clip(yf, 0, 23), (th + np.pi) / (2 * np.pi) * 24 - .5], order=1, mode='grid-wrap')
        t = t + .06 - .34 * ss(1 - r / np.maximum(hi, 1), .06, .34)
        f = (p[..., 1] - p[cov][:, 1].min()) / np.ptp(p[cov][:, 1])
        t = t - .22 * (1 - ss(np.minimum(f, 1 - f), 0, .13))
        t = t + .20 * np.exp(-((f - .27) / .07) ** 2) + .14 * np.exp(-((f - .62) / .07) ** 2)
        t = t + .05 * noise((th + np.pi) * 60, 9) + .03 * noise((th + np.pi) * 160, 10)
        w = 0
    at = [.05, .28, .52, .78, 1.05]
    o = ladder(t, BLOND, at) * (1 - w) + ladder(t, PINK, at) * w
    return save(fill(o, cov), k)


def do_cloth(k, src='K'):
    c = tex(k, src)
    cov = cover(k, c.shape[:2])
    sk, le, go, re = picks(c)
    if k == 'boot':
        o = grade(c, le, cov, LEATHER, .5, .8)
    elif k == 'glove':
        o = grade(c, le, cov, LEATHER, .5, .8)
    elif k == 'crown':
        o = grade(c, 1 - re, cov, GOLD, .4, .9)
    else:
        o = grade(c, le, cov, LEATHER, .5, .8)
        o = grade(o, go, cov, GOLD, .4, .9)
        o = grade(o, re, cov, RED_C, .35, 1)
        if k == 'coat':
            p = raster('coat', *c.shape[:2])[0]
            o = rank_red(o, .85 * re * ss(-p[..., 2], 465, 480), 'coat')
    return save(o, k)


def do_legs():
    c = tex('legs')
    cov = cover('legs', c.shape[:2])
    sk = ss(c[..., 0], 95, 130) * ss(c[..., 1] / np.maximum(c[..., 0], 1), .40, .48)
    o = grade(c, sk, cov, SKIN_L, .12, .97)
    # [EXTRA] knee blotches sit in the K texture itself: mostly even skin tone, shaded by surface direction
    p, n, cv = raster('legs', *c.shape[:2])
    cx = np.where(p[..., 0] < 414.6, 369, 460)
    out = np.stack([p[..., 0] - cx, p[..., 1] + 40, np.zeros_like(cx)], -1).astype('f4')
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)
    n = np.where(((n * out).sum(-1) < -.2)[..., None], out, n)   # a few K normals point inwards
    t = .5 + .5 * (n @ np.array([-.18, -.80, .57], 'f4'))
    knee = .5 * np.exp(-((np.minimum(abs(p[..., 0] - 369), abs(p[..., 0] - 460)) / 12) ** 2) - ((p[..., 2] + 868) / 16) ** 2) * ss(-n[..., 1], .1, .6)
    q = ladder(t, [(186, 118, 111), (222, 160, 153), (244, 194, 189), (251, 211, 207), (255, 224, 220)], [0, .3, .6, .82, 1])
    q = q * (1 - knee[..., None]) + np.array([243, 170, 164], 'f4') * knee[..., None]
    w = (np.maximum(.85 * sk, p[..., 2] < -650) * cv)[..., None]
    return save(fill(o * (1 - w) + q * w, cv), 'legs')


def do_skirt():
    c = tex('skirt', 'J')                                    # J texture: without the dark polygons K added
    p, n, cov = raster('skirt', *c.shape[:2])
    re = picks(c)[3]
    o = grade(c, re, cov, RED_S, .35, 1)
    x, y, z = np.moveaxis(p, -1, 0)
    o = rank_red(o, re * (.72 + .28 * ss(z, -670, -590) * ss(-y, -20, 20)), 'skirt')
    # [EXTRA] stretched waistband: continue the pleats from just below it
    f = cov & (n[..., 1] < -.2) & (y < -50) & (abs(x - 415) < 70) & (z > -585) & (z < -556)
    X = np.clip(((x - 345) * 4).astype(int), 0, 559)
    Z = np.clip((-z - 545).astype(int), 0, 94)
    acc = np.zeros((95, 560, 3))
    cnt = np.zeros((95, 560))
    dep = np.full((95, 560), 1e9)
    np.minimum.at(dep, (Z[f], X[f]), y[f])
    f2 = f.copy()
    f2[f] = y[f] < dep[Z[f], X[f]] + 3
    np.add.at(acc, (Z[f2], X[f2]), o[f2])
    np.add.at(cnt, (Z[f2], X[f2]), 1)
    strip = N.gaussian_filter1d(acc.sum(0), 1.5, axis=0) / np.maximum(N.gaussian_filter1d(cnt.sum(0), 1.5), 1e-3)[:, None]
    band = cov & (z > -560) & (y < -40) & (abs(x - 415) < 70)
    a = (ss(z, -556, -540) * band)[..., None]
    o = o * (1 - a) + strip[X] * a
    ao = (1 - .42 * ss(z, -532, -492) * band)[..., None]
    o = o * ao
    save(fill(o, cov), 'skirt')
    col = np.median(o[cov & (re > .5)], 0)
    np.save(OUT / 'skirt_mid.npy', col)
    return 'skirt'


JOBS = {'head': (do_head,), 'upper': (do_upper,), 'throat': (do_throat,), 'backhair': (do_hair, 'backhair'), 'fringe': (do_hair, 'fringe'),
        'curl_1': (do_code_hair, 'curl_1'), 'curl_-1': (do_code_hair, 'curl_-1'), 'updo': (do_code_hair, 'updo'),
        'updo_reflected': (do_code_hair, 'updo_reflected'), 'coat': (do_cloth, 'coat'), 'sleeve': (do_cloth, 'sleeve'),
        'collar': (do_cloth, 'collar'), 'boot': (do_cloth, 'boot'), 'glove': (do_cloth, 'glove'), 'crown': (do_cloth, 'crown'),
        'legs': (do_legs,), 'skirt': (do_skirt,)}
if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[3].split(',') if len(sys.argv) > 3 else list(JOBS)
    with ProcessPoolExecutor(5) as ex:
        for r in [ex.submit(*JOBS[k]) for k in todo]:
            print(r.result(), flush=True)
