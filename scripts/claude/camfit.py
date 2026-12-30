"""뽑은 모형을 입력 앞그림에 겹치는 카메라를 찾는다. 인자: glb 입력그림 각도(도, 0이면 원근 없음). 거리, 배율, 위치를 실루엣으로 맞춘다."""
import sys, numpy as np, glb
from PIL import Image
from scipy import ndimage as N
from scipy.optimize import minimize
def project(v, p, fov):
    d, k, x, y = p; w = d / (d + v[:, 1]) if fov else 1.; return 512 + x + v[:, 0] * k * w, 512 + y - v[:, 2] * k * w
def mask(u, w, n=256):
    m = np.zeros((n, n), bool); a = (np.c_[w, u] * n / 1024).astype(int).clip(0, n - 1); m[a[:, 0], a[:, 1]] = True; return N.binary_fill_holes(N.binary_closing(m, iterations=1))
def fit(v, img, fov):
    t = np.asarray(Image.open(img).convert('L').resize((256, 256), Image.BOX)) > 10; t = N.binary_fill_holes(t); D = N.distance_transform_edt(t) - N.distance_transform_edt(~t); s = v[::7]
    d0 = .5 / np.tan(np.radians(fov / 2)) + .5 if fov else 9e9
    def cost(q):
        m = mask(*project(s, (d0, q[0] * 1000, q[1] * 100, q[2] * 100), fov)); return (np.abs(D) * (m != t)).sum() / t.sum() * 100
    best = min((minimize(cost, (k, 0, y), method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-4, maxiter=300, initial_simplex=[(k, 0, y), (k * 1.04, 0, y), (k, .05, y), (k, 0, y + .05)])) for k in (.95, 1.02, 1.1) for y in (-.1, .0, .1)), key=lambda r: r.fun)
    q = best.x; p = (d0, q[0] * 1000, q[1] * 100, q[2] * 100); m = mask(*project(s, p, fov)); return p, (m & t).sum() / (m | t).sum()
if __name__ == '__main__':
    v, f, c, J = glb.load(sys.argv[1]); fov = float(sys.argv[3]); p, i = fit(v, sys.argv[2], fov); print('카메라', [round(float(x), 3) for x in p], '겹침', round(float(i), 4))
    u, w = project(v, p, fov); im = np.asarray(Image.open(sys.argv[2]).convert('RGB')).copy(); o = np.argsort(-v[:, 1]); z = np.zeros((1024, 1024, 3), 'u1'); z[w[o].astype(int).clip(0, 1023), u[o].astype(int).clip(0, 1023)] = (np.clip(c[o, :3], 0, 1) ** (1 / 2.2) * 255).astype('u1')
    Image.fromarray(np.hstack([im, z, (im * .5 + z * .5).astype('u1')])).resize((1536, 512)).save(sys.argv[4])
