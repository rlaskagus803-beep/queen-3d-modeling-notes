"""boot_F.py <in npz> <out npz> [u,v of a plain leather texel] : round the boot opening and take away the bar in front of it.
The bar is the far rim of the opening. The front picture shows it above the tongue, and the reconstruction set it in the front plane.
Units are metres in the GLB frame of the boot: x right, y up, z front."""
import sys
import numpy as np
CX, CZ = .0652, .067
HX, HF, HB = .0632, .0565, .0655          # half axes of the round opening: side, front, back


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def merge(v):
    return np.unique(v.round(6), axis=0, return_inverse=True)[1].reshape(-1)


def normals(v, f, key):
    m = key.max() + 1
    p = np.zeros((m, 3)); p[key] = v
    k = key[f]
    fn = np.cross(p[k[:, 1]] - p[k[:, 0]], p[k[:, 2]] - p[k[:, 0]])
    n = np.zeros((m, 3))
    for i in range(3):
        np.add.at(n, k[:, i], fn)
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15))[key]


def split(V, UV, NR, F, pick, key):
    """1 to 4 split. Neighbours, also across UV seams, are divided to match so that no crack opens."""
    ek = lambda a, b: (min(key[a], key[b]), max(key[a], key[b]))
    marked = {ek(a, b) for t in F[pick] for a, b in zip(t, np.roll(t, -1))}
    A, mid, new = [list(V), list(UV), list(NR)], {}, []
    touch = np.isin(key[F], np.unique(key[F[pick]])).sum(1) >= 2

    def half(a, b):
        q = (min(a, b), max(a, b))
        if q not in mid:
            mid[q] = len(A[0])
            for L in A:
                L.append((L[a] + L[b]) / 2)
        return mid[q]
    for t in F[touch]:
        e = [half(a, b) if ek(a, b) in marked else None for a, b in zip(t, np.roll(t, -1))]
        a, b, c = t
        n = sum(q is not None for q in e)
        if n == 0:
            new.append((a, b, c))
        elif n == 3:
            new += [(a, e[0], e[2]), (e[0], b, e[1]), (e[2], e[1], c), tuple(e)]
        else:
            while e[0] is None or (n == 2 and e[1] is None):
                a, b, c, e = b, c, a, e[1:] + e[:1]
            new += [(a, e[0], c), (e[0], b, c)] if n == 1 else [(e[0], b, e[1]), (a, e[0], e[1]), (a, e[1], c)]
    return (*map(np.array, A), np.vstack([F[~touch], np.array(new)]))


def tongue_top(x):
    """upper edge of the tongue, with round corners"""
    e = np.abs(x - .0665) - .027
    return .3668 - .0105 * np.clip(e / .012, 0, 1) ** 2.4


T = np.radians(np.arange(-180, 181, 6))


def polar(p):
    return np.arctan2(p[:, 0] - CX, p[:, 2] - CZ), np.hypot(p[:, 0] - CX, p[:, 2] - CZ)      # 0 = front


def measure(v, f, zf):
    """outer radius of the shaft for each bearing and height. The front plane is taken without laces and bow."""
    Y = np.array([.16, .20, .24, .27, .30, .32, .335, .347])
    out = []
    for y in Y:
        t = v[f]; d = t[:, :, 1] - y
        m = (d.min(1) < 0) & (d.max(1) >= 0)
        q = []
        for a, e in zip(t[m], d[m]):
            s = [a[i] + (a[j] - a[i]) * e[i] / (e[i] - e[j]) for i, j in ((0, 1), (1, 2), (2, 0)) if (e[i] < 0) != (e[j] < 0)]
            if len(s) == 2:
                q += [s[0] + (s[1] - s[0]) * k for k in np.linspace(0, 1, 8)]
        q = np.array(q)
        th, r = polar(q)
        z = np.interp(y, *zf)
        keep = (q[:, 2] < z + .0015) & ~((np.abs(th) > np.radians(168)))          # back seam strip stands out a little
        R = [r[keep & (np.abs((th - a + np.pi) % (2 * np.pi) - np.pi) < np.radians(4))].max(initial=0) for a in T]
        R = np.array(R); ok = R > 0
        R = np.interp(T, T[ok], R[ok])
        fr = np.abs(T) < np.radians(38)
        R[fr] = np.minimum((z - CZ) / np.cos(T[fr]), .09)
        for _ in range(2):
            R[1:-1] = .5 * R[1:-1] + .25 * (R[:-2] + R[2:])
        out.append(R)
    return Y, np.array(out)


def fit(v, f):
    zf = (np.array([.16, .2, .26, .30, .33, .352]), np.array([.112, .1135, .1150, .1190, .1200, .1205]))
    Y, R = measure(v, f, zf)
    hx, hf, hb = HX, HF, HB
    s, c = np.sin(T), np.cos(T)
    E = 1 / np.sqrt((s / hx) ** 2 + (c / np.where(c > 0, hf, hb)) ** 2)
    k = E[None] / R
    q = dict(Y=Y, k=k, rims=np.zeros((0, len(TF))))
    # rim of the side and back wall, tongue left out: measured on the rounded shape and levelled in passes
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = e[v[e, 1].min(1) > .335]
    for _ in range(6):
        o = shape(v, q)
        o = np.vstack([o[e[:, 0]] * (1 - t) + o[e[:, 1]] * t for t in np.linspace(0, 1, 7)])
        th, r = polar(o)
        rim = []
        wall = r > np.interp(th, T, .84 * E)
        for a in TF:
            m = wall & (np.abs((th - a + np.pi) % (2 * np.pi) - np.pi) < np.radians(1.6)) & (o[:, 1] < (.3540 if abs(a) < np.radians(50) else 1))
            rim.append(o[m, 1].max() if m.any() else np.nan)
        rim = np.array(rim); ok = ~np.isnan(rim)
        q['rims'] = np.vstack([q['rims'], np.interp(TF, TF[ok], rim[ok])])
    return q


TF = np.radians(np.arange(-180, 181, 2))
WANT = np.where(np.abs(TF) > np.radians(90), .3545, .3535)


def level(o, rims, E_):
    for rim in rims:
        th, r = polar(o)
        k = ramp(np.abs(th), np.radians(33), np.radians(38)) * ramp(r / np.interp(th, T, E_), .60, .72)
        w, m = np.interp(th, TF, WANT), np.interp(th, TF, rim)
        lo = w - .016
        y = o[:, 1]
        t = np.clip((y - lo) / np.maximum(m - lo, .004), 0, 1.0)
        new = np.where(y > lo, lo + t * (w - lo), y)
        o[:, 1] = y + (new - y) * k
    return o


def shape(v, q):
    th, r = polar(v)
    y = v[:, 1]
    yi = np.clip(np.interp(y, q['Y'], np.arange(len(q['Y']))), 0, len(q['Y']) - 1.001)
    i = yi.astype(int); u = yi - i
    ti = np.clip((th - T[0]) / (T[1] - T[0]), 0, len(T) - 1.001)
    j = ti.astype(int); w = ti - j
    K = q['k']
    k = (K[i, j] * (1 - u) + K[i + 1, j] * u) * (1 - w) + (K[i, j + 1] * (1 - u) + K[i + 1, j + 1] * u) * w
    s = 1 + (k - 1) * ramp(y, .19, .31)
    o = v.copy()
    o[:, 0] = CX + (v[:, 0] - CX) * s
    o[:, 2] = CZ + (v[:, 2] - CZ) * s
    s_, c_ = np.sin(T), np.cos(T)
    return level(o, q['rims'], 1 / np.sqrt((s_ / HX) ** 2 + (c_ / np.where(c_ > 0, HF, HB)) ** 2))


def cut_bar(v, f, uv, nr):
    """cut along the tongue edge in the front layer and close the openings"""
    side = lambda p: p[:, 1] - np.where(np.abs(p[:, 0] - .0665) < .0400, tongue_top(p[:, 0]), .3535)
    front = v[:, 2] > .092
    d = np.where(front, side(v), -1)
    V, U, N = list(v), list(uv), list(nr)
    faces, cache = f[(d[f] <= 0).all(1)].tolist(), {}
    for t in f[(d[f] <= 0).any(1) & ~(d[f] <= 0).all(1)]:
        if not front[t].all():
            faces.append(t.tolist()); continue
        p = []
        for a, b in zip(t, np.roll(t, -1)):
            if d[a] <= 0:
                p.append(a)
            if (d[a] <= 0) != (d[b] <= 0):
                i, j = min(a, b), max(a, b)
                if (i, j) not in cache:
                    s = d[i] / (d[i] - d[j]); cache[i, j] = len(V)
                    for L in (V, U, N):
                        L.append(L[i] + s * (L[j] - L[i]))
                p.append(cache[i, j])
        faces += [[p[0], p[i], p[i + 1]] for i in range(1, len(p) - 1)]
    V, U, N, F = np.array(V), np.array(U), np.array(N), np.array(faces)
    key = merge(V)
    F = F[(key[F][:, 0] != key[F][:, 1]) & (key[F][:, 1] != key[F][:, 2]) & (key[F][:, 2] != key[F][:, 0])]
    lab = np.arange(key.max() + 1); k = key[F]
    while True:
        new = lab.copy(); np.minimum.at(new, k.ravel(), np.repeat(lab[k].min(1), 3)); new = new[new]
        if (new == lab).all():
            break
        lab = new
    ids, cnt = np.unique(lab[k[:, 0]], return_counts=True)
    print('pieces', sorted(cnt.tolist(), reverse=True)[:12])
    small = ids[cnt < 60]
    top = [i for i in small if V[F[lab[k[:, 0]] == i].ravel(), 1].min() > .35]
    F = F[~np.isin(lab[k[:, 0]], top)]
    # boundary edges along the cut
    from collections import defaultdict
    k = key[F]
    cnt = defaultdict(int); rep = {}
    for t, q in zip(F, k):
        for a, b, i, j in zip(q, np.roll(q, -1), t, np.roll(t, -1)):
            cnt[a, b] += 1; rep[a, b] = (i, j)
    pos = np.zeros((key.max() + 1, 3)); pos[key] = V
    edge = {a: b for (a, b) in cnt if (b, a) not in cnt and min(pos[a][1], pos[b][1]) > .345 and min(pos[a][2], pos[b][2]) > .085}
    loops, seen = [], set()
    for s in list(edge):
        if s in seen:
            continue
        L, p = [], s
        while p in edge and p not in seen:
            seen.add(p); L.append(p); p = edge[p]
        if p == s and len(L) > 2:
            loops.append(L)
    print('openings closed', [len(L) for L in loops], 'edge points', len(edge))
    first = {}
    for i, a in enumerate(key):
        first.setdefault(a, i)
    dark = U[np.argmin(np.abs(V - [.0665, .352, .115]).sum(1))]
    Vn, Un, Nn, Fn = [V], [U], [N], [F]
    base = len(V)
    for L in loops:                     # ear clipping in the plane of x and z, so that a long thin opening is filled well
        P = pos[L]
        q = P[:, [0, 2]].copy()
        A = .5 * (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum()
        o = list(range(len(L)))
        sg = np.sign(A) or 1
        tri = []
        cr = lambda a, b, c: sg * ((q[b, 0] - q[a, 0]) * (q[c, 1] - q[a, 1]) - (q[b, 1] - q[a, 1]) * (q[c, 0] - q[a, 0]))
        while len(o) > 3:
            best = None
            for i in range(len(o)):
                a, b, c = o[i - 1], o[i], o[(i + 1) % len(o)]
                if cr(a, b, c) <= 0 or any(cr(a, b, e) > 0 and cr(b, c, e) > 0 and cr(c, a, e) > 0 for e in o if e not in (a, b, c)):
                    continue
                l = np.linalg.norm(P[a] - P[c])
                if best is None or l < best[0]:
                    best = (l, i, (a, b, c))
            if best is None:
                best = (0, 0, (o[-1], o[0], o[1]))
            tri.append(best[2]); o.pop(best[1])
        tri.append(tuple(o))
        Vn.append(P); Un.append(np.repeat(dark[None], len(L), 0)); Nn.append(np.repeat([[0, 1., 0]], len(L), 0))
        Fn.append(np.array(tri)[:, ::-1] + base); base += len(L)
    return np.vstack(Vn), np.vstack(Fn), np.vstack(Un), np.vstack(Nn)


def binding(uv_at):
    """rounded edge strip along the rim, as in the drawing. It also covers the worn rim of the reconstruction."""
    a = np.radians(np.linspace(38, 322, 85))
    E_ = 1 / np.sqrt((np.sin(a) / HX) ** 2 + (np.cos(a) / np.where(np.cos(a) > 0, HF, HB)) ** 2) - .0040
    drop = .0045 * (1 - ramp(np.minimum(a, 2 * np.pi - a), np.radians(38), np.radians(50))) ** 1.5
    y = np.interp(np.minimum(a, 2 * np.pi - a), np.radians([38, 90, 110, 180]), [.3528, .3531, .3539, .3541]) - drop
    c = np.stack([CX + E_ * np.sin(a), y, CZ + E_ * np.cos(a)], 1)
    t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    o = np.stack([np.sin(a), 0 * a, np.cos(a)], 1); o -= (o * t).sum(1)[:, None] * t; o /= np.linalg.norm(o, axis=1, keepdims=True)
    u = np.cross(t, o); u *= np.sign(u[:, 1:2])
    b = np.arange(10) / 10 * 2 * np.pi
    w = np.minimum(1, np.minimum(np.arange(85), 84 - np.arange(85)) / 2 + .25)[:, None, None]
    ring = np.cos(b)[None, :, None] * o[:, None] * .0032 + np.sin(b)[None, :, None] * u[:, None] * .0024
    v = c[:, None] + ring * w
    n = np.cos(b)[None, :, None] * o[:, None] / .0032 + np.sin(b)[None, :, None] * u[:, None] / .0024
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    i, j = np.meshgrid(np.arange(84), np.arange(10), indexing='ij')
    p, q, r, s = i * 10 + j, i * 10 + (j + 1) % 10, (i + 1) * 10 + j, (i + 1) * 10 + (j + 1) % 10
    f = np.concatenate([np.stack([p, r, q], -1).reshape(-1, 3), np.stack([q, r, s], -1).reshape(-1, 3)])
    f = np.vstack([f, [[0, k, k + 1] for k in range(1, 9)], [[840, 840 + k + 1, 840 + k] for k in range(1, 9)]])
    v, n = v.reshape(-1, 3), n.reshape(-1, 3)
    # backing behind the bow, where the reconstruction has a hole and the leg would show
    g, k = np.meshgrid(np.radians(np.linspace(-24, 24, 9)), [.300, .349], indexing='ij')
    pv = np.stack([CX + .0425 * np.sin(g), k, CZ + .0425 * np.cos(g)], -1).reshape(-1, 3)
    pn = np.stack([np.sin(g), 0 * g, np.cos(g)], -1).reshape(-1, 3)
    i = np.arange(8) * 2
    pf = np.vstack([np.stack([i, i + 2, i + 1], 1), np.stack([i + 1, i + 2, i + 3], 1)]) + len(v)
    if (np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]]) * n[f[0, 0]]).sum() < 0:
        f = f[:, ::-1]
    v, n, f = np.vstack([v, pv]), np.vstack([n, pn]), np.vstack([f, pf])
    return v, f, np.repeat(uv_at[None], len(v), 0), n


def run(d, uv_at=None):
    v, f, uv, nr = d['v'].astype(float), d['f'].astype(int), d['uv'].astype(float), d['normal'].astype(float)
    for _ in range(2):
        t = v[f]
        pick = (t[:, :, 1].max(1) > .349) & (t[:, :, 2].min(1) > .088) & (np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1) > .003)
        v, uv, nr, f = split(v, uv, nr, f, pick, merge(v))
    v1, f1, u1, n1 = cut_bar(v, f, uv, nr)
    q = fit(v1, f1)
    print('rim min and max by pass, mm', [(round(x.min() * 1000, 1), round(x.max() * 1000, 1)) for x in q['rims']], 'scale', q['k'][-1].min().round(2), q['k'][-1].max().round(2))
    v2 = shape(v1, q)
    key = merge(v1)
    a, b = normals(v1, f1, key), normals(v2, f1, key)
    if (a * n1).sum(1).mean() < 0:
        a, b = -a, -b
    w = np.minimum(1, np.linalg.norm(v2 - v1, axis=1) / .0008)[:, None]
    n2 = n1 * (1 - w) + b * w
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-9)
    if uv_at is not None:
        bv, bf, bu, bn = binding(np.asarray(uv_at, float))
        f1 = np.vstack([f1, bf + len(v2)]); v2, u1, n2 = np.vstack([v2, bv]), np.vstack([u1, bu]), np.vstack([n2, bn])
    return dict(v=v2, f=f1, uv=u1, normal=n2), q


if __name__ == '__main__':
    d, q = run(np.load(sys.argv[1]), [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else None)
    np.savez(sys.argv[2], **d)
    np.savez(sys.argv[2].replace('.npz', '_shape.npz'), **q)
    print('triangles', len(np.load(sys.argv[1])['f']), '->', len(d['f']), 'lowest changed point', d['v'][:, 1].min())
