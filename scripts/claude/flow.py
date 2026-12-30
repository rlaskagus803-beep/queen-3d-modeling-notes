"""모형을 뽑은 색으로 그린 그림과 입력 그림을 비교해, 어긋난 만큼 부드럽게 당기는 표를 만든다."""
import numpy as np
from scipy import ndimage as N
def splat(u, w, r, col, G):
    a, b = (w * G / 1024).astype(int), (u * G / 1024).astype(int); ok = (a >= 0) & (a < G) & (b >= 0) & (b < G); a, b, r, col = a[ok], b[ok], r[ok], col[ok]; o = np.argsort(-r); im = np.zeros((G, G, 3)); z = np.full((G, G), 9e9); im[a[o], b[o]] = col[o]; z[a[o], b[o]] = r[o]; h = z > 1e9; near = N.minimum_filter(z, 5); bad = h | (z > near + .02); m = N.binary_closing(~h, iterations=2); i = N.distance_transform_edt(bad, return_distances=False, return_indices=True); im = im[i[0], i[1]] * m[..., None]; return im, m
def feat(im, m, s):
    x = np.dstack([im, im.mean(2)]); g = lambda y: N.gaussian_filter(y, (s, s, 0)); mu = g(x); sd = np.sqrt(np.maximum(g(x * x) - mu * mu, 0)) + .06; e = N.gaussian_gradient_magnitude(m.astype(float), 1.) * 4; return np.dstack([(x - mu) / sd * .5, m * 1.2, e, im / (im.max(2, keepdims=True) + .15) * .6])
def match(F0, F1, rad, sig, lam, base=None, wm=None):
    """F0(모형) 자리마다 F1(그림)에서 가장 비슷한 이동량을 찾는다. 단위는 픽셀"""
    H, W = F0.shape[:2]; yy, xx = np.mgrid[:H, :W].astype(float)
    if base is not None: F1 = np.stack([N.map_coordinates(F1[..., i], [yy + base[0], xx + base[1]], order=1, mode='nearest') for i in range(F1.shape[2])], -1)
    st = 4; C = []; S = []; wn = None if wm is None else N.gaussian_filter(wm, sig, truncate=2.5) + 1e-3
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1): q_ = ((F0 - np.roll(F1, (-dy, -dx), (0, 1))) ** 2).sum(2); C.append((N.gaussian_filter(q_, sig, truncate=2.5) if wm is None else N.gaussian_filter(q_ * wm, sig, truncate=2.5) / wn)[::st, ::st] + lam * (dx * dx + dy * dy)); S.append((dy, dx))
    C = np.array(C); S = np.array(S, float); mn = C.min(0); w = np.exp(-(C - mn) / .06); w /= w.sum(0); fl = np.tensordot(S.T, w, (1, 0)); conf = np.clip(np.median(C, 0) - mn, 0, None) + 1e-4; conf = conf if wm is None else conf * np.clip(wn[::st, ::st], 0, 1) + 1e-6; g = 2.2; fl = np.stack([N.gaussian_filter(f * conf, g) / N.gaussian_filter(conf, g) for f in fl]); f = np.stack([N.zoom(q, st, order=1)[:H, :W] for q in fl]); return f if base is None else f + np.stack([N.map_coordinates(base[i], [yy, xx], order=1) for i in (0, 1)])
def kfeat(im, m, s):
    """재질 지도(살, 금, 빨강, 자주, 검정)와 테두리로 견준다. 색감이 달라도 경계가 맞는다"""
    ss = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1)); r, g, b = np.moveaxis(im, -1, 0); mx = im.max(2) + 1e-6; y = ss(((g - b) / mx - .19) / .1); sk = ss((r - .42) / .16) * ss((g / mx - .46) / .12) * ss((b / mx - .34) / .1) * (1 - y); go = ss((r - .2) / .15) * ss((g / mx - .42) / .14) * y * (1 - sk); rd = ss((r - .12) / .2) * ss((.52 - g / mx) / .14) * (1 - sk) * (1 - go); x = np.dstack([sk, go * 1.5, rd * .8]) * m[..., None]; L = im.mean(2); mu = N.gaussian_filter(L, s); sd = np.sqrt(np.maximum(N.gaussian_filter(L * L, s) - mu * mu, 0)) + .05; return np.dstack([x, m * 1.2, (L - mu) / sd * .3 * m]).astype('f4')
def flow(u, w, r, col, img):
    """1024 틀에서 쓰는 이동표(2,512,512)를 준다"""
    from PIL import Image; f = None; I = Image.fromarray((img.clip(0, 1) * 255).astype('u1'))
    for G, rad, sig, st in ((256, 8, 5., 9), (512, 3, 5., 12), (1024, 3, 5., 16)):
        a, m = splat(u, w, r, col, G); m = N.binary_closing(m, iterations=2); J = np.asarray(I.resize((G, G), Image.BOX)) / 255.; mj = N.binary_fill_holes(J.max(2) > .035)
        F0, F1 = (np.dstack([feat(a, m, st) * .5, kfeat(a, m, st)]), np.dstack([feat(J, mj, st) * .5, kfeat(J, mj, st)])) if G == 256 else (kfeat(a, m, st), kfeat(J, mj, st))
        f = match(F0, F1, rad, sig, .003, None if f is None else np.stack([N.zoom(q, 2, order=1) for q in f]) * 2)
        if G == 512: keep = (a, J)
    return f[:, ::2, ::2].copy(), keep
