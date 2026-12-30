"""head_neck_F.py <surface_E> <head source npz> <head source png> <out dir>
The skull's own neck stump sat about 15 px behind the page 31 tube and showed below the jaw.
Here the stump is drawn in to one smooth nape, and the tube takes that nape as its upper outline.
Units are artwork pixels; h is the artwork row (down)."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
E, src, png, dst = map(Path, sys.argv[1:5])
CX, CY = 422.6, -5.5


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


B = np.load(src)
v0, f, uv, nr0 = B['v'].astype(float), B['f'].astype(int), B['uv'], B['normal'].astype(float)
key = np.unique(v0.round(3), axis=0, return_inverse=True)[1].reshape(-1)
H = [180, 188, 192, 196, 200, 203, 206, 209, 213, 218, 224]
junction = [12, 5, .5, -3, -4.5, -9, -12, -15, -18, -20, -20]       # crease between jaw and neck
w_old = [35, 31.5, 30, 29, 28, 27.5, 27.5, 26.5, 23, 20, 19]          # half width of the stump
w_new = [35, 31.3, 29.2, 27, 24.8, 23.3, 22.5, 22.1, 21.8, 20, 19]
b_old = [31.5, 30.8, 30.2, 29.8, 29.5, 29.5, 29.5, 28, 23.5, 18, 16]  # back of the stump
b_new = [31.5, 30.4, 29.2, 27.4, 25, 22.8, 20.8, 19, 17, 15, 13.5]
v = v0.copy()
h = -v[:, 2]
yj = np.interp(h, H, junction)
neck = ramp(v[:, 1], yj, yj + 7) * ramp(h, 180, 186)
v[:, 0] += (v[:, 0] - CX) * (np.interp(h, H, w_new) / np.interp(h, H, w_old) - 1) * neck
yb, yn = np.interp(h, H, b_old), np.interp(h, H, b_new)
v[:, 1] += np.maximum(v[:, 1] - yj, 0) * ((yn - yj) / (yb - yj) - 1) * neck


def relax(v, sel, n):
    """Even out the drawn-in skin. Works on merged points so that UV seams stay closed."""
    m = key.max() + 1
    p = np.zeros((m, 3)); p[key] = v
    e = np.unique(np.sort(np.vstack([key[f][:, [0, 1]], key[f][:, [1, 2]], key[f][:, [2, 0]]]), 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    w = np.zeros(m); w[key] = sel
    c = np.bincount(e.ravel(), minlength=m)[:, None]
    for _ in range(n):
        s = np.zeros((m, 3)); np.add.at(s, e[:, 0], p[e[:, 1]]); np.add.at(s, e[:, 1], p[e[:, 0]])
        p += .5 * w[:, None] * (s / np.maximum(c, 1) - p)
    return p[key]


v = relax(v, neck * ramp(h, 190, 197), 6)


def outline(p, f, h_, th):
    T = p[f]; q = -T[:, :, 2] - h_
    m = (q.min(1) < 0) & (q.max(1) >= 0)
    r = np.zeros(len(th))
    u = np.stack([np.cos(th), np.sin(th)], 1)
    for t, e in zip(T[m], q[m]):
        s = [t[i] + (t[j] - t[i]) * e[i] / (e[i] - e[j]) for i, j in ((0, 1), (1, 2), (2, 0)) if (e[i] < 0) != (e[j] < 0)]
        if len(s) != 2:
            continue
        a, b = s[0][:2] - [CX, CY], s[1][:2] - [CX, CY]
        d = b - a
        den = u[:, 0] * d[1] - u[:, 1] * d[0]
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        t_ = (a[0] * d[1] - a[1] * d[0]) / den
        k = (a[0] * u[:, 1] - a[1] * u[:, 0]) / den
        r = np.where((k >= -1e-6) & (k <= 1 + 1e-6) & (t_ > 0), np.maximum(r, t_), r)
    return r


N = 48
th = np.arange(N) / N * 2 * np.pi
old = np.load(E / 'neck.npz')
ov = old['v'].reshape(6, 25, 3).astype(float)
oh = -ov[:, 0, 2]
orad = np.array([outline(old['v'].astype(float), old['f'].astype(int), x, th) for x in np.clip(oh, oh[0] + .01, oh[-1] - .01)])
rows = np.array([200, 202, 204, 206, 208, 210, 213, 217, 221, 226, 232, 239, 246, 255, 264.])
tube = np.array([[np.interp(x, oh, orad[:, i]) for i in range(N)] for x in rows])
back = ramp(np.sin(th), -.15, .4)
R = tube.copy()
for i, x in enumerate(rows):
    if x <= 217:
        r = outline(v, f, x, th)
        r = np.where(r > 0, r, tube[i])
        for _ in range(3):
            r = .5 * r + .25 * (np.roll(r, 1) + np.roll(r, -1))
        R[i] += (r - tube[i]) * back
R[8] = R[8] + (R[7] - tube[7]) * .55
R[9] = R[9] + (R[7] - tube[7]) * .2
off = np.interp(rows, [200, 202, 204, 206, 212, 264], [-.9, -.4, .25, .6, .7, .0])
R += off[:, None] * back
for _ in range(2):                      # even the nape from row to row
    R[1:-1] = .5 * R[1:-1] + .25 * (R[:-2] + R[2:])
# keep the rest of the stump inside the tube
h = -v[:, 2]
rel = v[:, :2] - [CX, CY]
a = np.arctan2(rel[:, 1], rel[:, 0]) % (2 * np.pi)
rad = np.hypot(*rel.T)
ii = a / (2 * np.pi) * N
i0 = np.floor(ii).astype(int) % N
fr = ii - np.floor(ii)
Rt = np.stack([np.interp(h, rows, R[:, i]) for i in range(N)], 1)
lim = Rt[np.arange(len(v)), i0] * (1 - fr) + Rt[np.arange(len(v)), (i0 + 1) % N] * fr
yj = np.interp(h, H, junction)
chin = ramp(v[:, 1], yj - 4, yj + 3)     # jaw and chin stay where they were
target = np.minimum(rad, lim * .94)
wt = ramp(h, 209, 213) * chin
new = rad + (target - rad) * wt
v[:, :2] = [CX, CY] + rel * (new / np.maximum(rad, 1e-6))[:, None]


def normals(v, f, key):
    m = key.max() + 1
    p = np.zeros((m, 3)); p[key] = v
    k = key[f]
    fn = np.cross(p[k[:, 1]] - p[k[:, 0]], p[k[:, 2]] - p[k[:, 0]])
    n = np.zeros((m, 3))
    for i in range(3):
        np.add.at(n, k[:, i], fn)
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))[key]


n0, n1 = normals(v0, f, key), normals(v, f, key)
if (n0 * nr0).sum(1).mean() < 0:
    n1 = -n1
w = np.minimum(1, np.linalg.norm(v - v0, axis=1) / .4)[:, None]
nr = nr0 * (1 - w) + n1 * w
nr /= np.linalg.norm(nr, axis=1, keepdims=True)
# near the join the skull takes the direction of the tube, so that no edge shows
dR = np.gradient(R, rows, axis=0)
Rh = np.stack([np.interp(h, rows, dR[:, i]) for i in range(N)], 1)[np.arange(len(v)), i0]
dt = (np.roll(R, -1, 1) - np.roll(R, 1, 1)) / (4 * np.pi / N)
Rq = np.stack([np.interp(h, rows, dt[:, i] / R[:, i]) for i in range(N)], 1)[np.arange(len(v)), i0]
tn_ = np.stack([np.cos(a) + Rq * np.sin(a), np.sin(a) - Rq * np.cos(a), Rh], 1)
tn_ /= np.linalg.norm(tn_, axis=1, keepdims=True)
wn = (ramp(h, 194, 202) * ramp(v[:, 1], yj, yj + 6))[:, None]
nr = nr * (1 - wn) + tn_ * wn
nr /= np.linalg.norm(nr, axis=1, keepdims=True)
np.savez(dst / 'head.npz', v=v, f=B['f'], uv=uv, normal=nr)
print('head points moved', int((np.linalg.norm(v - v0, axis=1) > .05).sum()), 'largest', np.linalg.norm(v - v0, axis=1).max().round(1))
face = (v0[:, 1] < -30) | (v0[:, 2] > -180)
print('largest move on face and skull', np.linalg.norm(v - v0, axis=1)[face].max().round(3))

# tube mesh
j = np.arange(N + 1)
P = np.stack([CX + R[:, j % N] * np.cos(th[j % N]), CY + R[:, j % N] * np.sin(th[j % N]), -np.repeat(rows[:, None], N + 1, 1)], -1)
M = len(rows)
idx = np.arange(M * (N + 1)).reshape(M, N + 1)
a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
tf = np.vstack([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
tv = P.reshape(-1, 3)
tk = (idx % (N + 1) % N + (idx // (N + 1)) * N).ravel()
tn = normals(tv, tf, tk)
if (tn[:, :2] * (tv[:, :2] - [CX, CY])).sum() < 0:
    tf, tn = tf[:, ::-1], -tn
vv = (rows - rows[0]) / (rows[-1] - rows[0]) * .98 + .01
np.savez(dst / 'neck.npz', v=tv, f=tf, uv=np.stack([np.tile(j / N, M), np.repeat(vv, N + 1)], 1), normal=tn)

# colour: starts from the head's own colour where the two meet, then passes into the page 31 neck colour of version E
tex = np.asarray(Image.open(png).convert('RGB')).astype(float)
S = len(tex)
g = np.array([(i / 8, k / 8) for i in range(9) for k in range(9 - i)]); g = np.c_[1 - g.sum(1), g]
sel = (h[f].max(1) > 200) & (h[f].min(1) < 210)
p = np.einsum('kb,fbc->fkc', g, v[f[sel]]).reshape(-1, 3)
q = np.einsum('kb,fbc->fkc', g, uv[f[sel]]).reshape(-1, 2)
r_ = np.hypot(p[:, 0] - CX, p[:, 1] - CY)
a_ = np.arctan2(p[:, 1] - CY, p[:, 0] - CX) % (2 * np.pi)
ok = (np.abs(-p[:, 2] - 205.5) < 2) & (np.abs(r_ / np.interp(a_, np.r_[th, 2 * np.pi], np.r_[R[3], R[3][0]]) - 1) < .08)
cc = tex[(q[ok, 1] * S).astype(int).clip(0, S - 1), (q[ok, 0] * S).astype(int).clip(0, S - 1)]
prev = np.asarray(Image.open(E / 'neck.png').convert('RGB')).astype(float)
W = prev.shape[1]
top = []
for i in range(W):
    u_ = i / W * 2 * np.pi
    m = np.abs((a_[ok] - u_ + np.pi) % (2 * np.pi) - np.pi) < .12
    top.append(np.median(cc[m], 0) if m.sum() > 8 and np.sin(u_) > -.25 else [np.nan] * 3)
top = np.array(top)
good = ~np.isnan(top[:, 0])
front = prev[4, int(.75 * W)]
fill = np.where(np.sin(np.arange(W) / W * 2 * np.pi)[:, None] < -.6, front, np.nan)
top = np.where(good[:, None], top, fill)
g2 = ~np.isnan(top[:, 0]); xi = np.arange(W)
top = np.stack([np.interp(xi, np.r_[xi[g2] - W, xi[g2], xi[g2] + W], np.tile(top[g2, i], 3)) for i in range(3)], 1)
for _ in range(6):
    top = .5 * top + .25 * (np.roll(top, 1, 0) + np.roll(top, -1, 0))
yy = np.linspace(0, 1, 256)
row = np.interp(yy, vv, rows)
rn = np.load(E / 'neck.npz')['uv'].reshape(6, 25, 2)[:, 0, 1]
low = np.stack([prev[(np.interp(row, oh, rn) * 255).astype(int).clip(0, 255), :, i] for i in range(3)], -1)
mix = ramp(row, 207, 226)[:, None, None]
out = top[None] * (1 - mix) + low * mix
Image.fromarray(out.clip(0, 255).round().astype('u1')).save(dst / 'neck.png')
print('colour at the join, side/back/front', top[0].round(), top[W // 4].round(), top[3 * W // 4].round(), 'samples', int(ok.sum()))
