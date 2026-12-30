"""collar_paint_F.py <surface_E dir> <out png> : even gold band, clean leather and skin on the sides and back of the collar.
The front (bearing within 55 degrees) keeps the paint of version E."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
E = Path(sys.argv[1])
U = np.load(E / 'upper.npz')
V, F, UV = U['v'].astype(float), U['f'].astype(int), U['uv'].astype(float)
im = np.asarray(Image.open(E / 'upper.png').convert('RGB')).astype('f4').copy()
S = len(im)
AX = (420.5, 1.)


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bearing(p):
    return np.degrees(np.arctan2(p[..., 0] - AX[0], -(p[..., 1] - AX[1])))


# texel positions
hF = -V[F][:, :, 2]
dist = np.hypot(V[F][:, :, 0] - AX[0], V[F][:, :, 1] - AX[1]).min(1)
T = np.full((S, S), np.nan, 'f4'); H = T.copy(); best = np.full((S, S), -9., 'f4')
for t in np.where((hF.min(1) < 305) & (dist < 115) & (np.abs(bearing(V[F]).mean(1)) > 45))[0]:
    q = UV[F[t]] * S - .5
    lo, hi = np.floor(q.min(0) - 3).astype(int).clip(0, S - 1), np.ceil(q.max(0) + 3).astype(int).clip(0, S - 1)
    X, Y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    a, b, c = q
    det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(det) < 1e-9:
        continue
    l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / det
    l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / det
    l = np.stack([l1, l2, 1 - l1 - l2], -1)
    m = l.min(-1)
    size = max(np.ptp(q[:, 0]), np.ptp(q[:, 1]), 1)
    ok = (m > -3 / size) & (m > best[Y, X])
    p = l @ V[F[t]]
    best[Y[ok], X[ok]] = m[ok]
    T[Y[ok], X[ok]] = bearing(p)[ok]
    H[Y[ok], X[ok]] = -p[..., 2][ok]
z = ~np.isnan(T)
t, h, c = T[z], H[z], im[z]
at = np.abs(t)
# collar rim by bearing
near = (np.hypot(V[:, 0] - AX[0], V[:, 1] - AX[1]) < 40) & (-V[:, 2] < 245)
bt, bh = bearing(V[near]), -V[near][:, 2]
gt = np.arange(-180, 181, 3)
rim = np.array([bh[np.abs((bt - g + 180) % 360 - 180) < 3].min() for g in gt])
rim[1:-1] = .5 * rim[1:-1] + .25 * (rim[:-2] + rim[2:])
lip = h - np.interp(t, gt, rim)
bound = np.interp(at, [55, 62, 75, 95, 120, 140, 180], [243.5, 244.5, 247, 248.6, 249, 250.5, 252])
side = ramp(at, 55, 61)
panel = ramp(at, 68, 64) * ramp(h, bound - 6, bound - 1)      # front leather that runs on below the collar
lum = c @ [.3, .55, .15]
orange = ramp(c[:, 1] - c[:, 2], 2, 14) * ramp(lum, 60, 100)


def smooth_map(sel, val, st, sh):
    """low-pass colour over bearing and row, from the selected texels"""
    A = np.zeros((100, 360, 3)); N = np.zeros((100, 360))
    i, j = ((h[sel] - 205)).astype(int).clip(0, 99), (t[sel] + 180).astype(int).clip(0, 359)
    np.add.at(A, (i, j), val[sel]); np.add.at(N, (i, j), 1)
    A /= np.maximum(N, 1)[..., None]; N = (N > 0).astype(float)
    def g(M, s, ax):
        k = np.exp(-.5 * (np.arange(-3 * s, 3 * s + 1) / s) ** 2)
        pad = [(0, 0)] * M.ndim; pad[ax] = (3 * s, 3 * s)
        M = np.pad(M, pad, mode='wrap' if ax == 1 else 'constant')
        return np.apply_along_axis(lambda x: np.convolve(x, k, 'valid'), ax, M)
    A = g(g(A * N[..., None], st, 1), sh, 0); N = g(g(N, st, 1), sh, 0)
    A /= np.maximum(N, 1e-6)[..., None]
    y, x = (h - 205.5).clip(0, 98.99), (t + 179.5) % 360
    y0, x0 = y.astype(int), x.astype(int); fy, fx = (y - y0)[:, None], (x - x0)[:, None]; x1 = (x0 + 1) % 360
    return (A[y0, x0] * (1 - fx) + A[y0, x1] * fx) * (1 - fy) + (A[y0 + 1, x0] * (1 - fx) + A[y0 + 1, x1] * fx) * fy


cloth = (lip > 7) & (h < bound - 2) & (lum < 200) & (orange < .3)
leather = np.maximum(smooth_map(cloth, c, 9, 3), [30, 22, 23])
skin_ok = (h > bound + 3) & (orange < .05) & (lum > 165) & (at > 60)
skin = smooth_map(skin_ok, c, 10, 6)
new = c.copy()
# skin first: orange stains and frayed leather
low = ramp(h, bound - 1, bound + .6)
fray = ramp(lum, 178, 150) * ramp(h, bound + 12, bound + 7)
a = np.maximum(orange, fray) * low
a = np.maximum(a, ramp(h, bound + 4, bound + 1) * low)
a = np.maximum(a, .85 * low * ramp(h, 303, 285) * ramp(at, 61, 66) * (lum > 120)) * side
# the front leather panel ends near bearing 60. Its dark or grey texels keep their paint
is_skin = np.maximum(orange, ramp(c[:, 0] - c[:, 1], 30, 50) * ramp(lum, 95, 125))
a *= np.maximum(is_skin, ramp(at, 64, 68))
new += (skin - new) * a[:, None]
# leather. The back keeps its own seams and shine from 135 degrees on
own = ramp(at, 128, 146) * np.where(at > 150, 1, (lum < 170) * (orange < .3)) * ramp(lip, 7, 8.2)
a = ramp(lip, 4.6, 5.4) * (1 - low) * side * (1 - own) * (1 - panel * (1 - np.maximum(orange, ramp(lum, 100, 130))))
new += (leather - new) * a[:, None]
edge = np.exp(-.5 * ((h - bound) / .55) ** 2) * side * (1 - own) * (1 - panel)
new *= (1 - .45 * edge)[:, None]
# gold band, tones of page 35
prof = np.stack([np.interp(lip, [-1, .4, 1.5, 2.6, 3.8, 4.7, 5.3], k) for k in ([150, 190, 232, 200, 150, 92, 30], [100, 134, 184, 144, 98, 54, 22], [34, 56, 100, 62, 34, 20, 22])], -1)
a = ramp(lip, 5.4, 4.8) * side
new += (prof - new) * a[:, None]
im[z] = new
Image.fromarray(im.clip(0, 255).round().astype('u1')).save(sys.argv[2], compress_level=4)
print('texels', int(z.sum()), 'changed', int((np.abs(new - c).max(1) > 3).sum()), 'largest rim row', rim.max().round(1))
