"""머리카락 그림을 Pixal3D 입력으로 바꾼다. 회색 민머리는 배경과 색이 비슷해서, 밑판의 머리 자리를 그림에 맞춰 찾은 다음 그 자리를 남긴다. 인자: 이름 앞 옆 뒤"""
import sys, numpy as np
from PIL import Image
from scipy import ndimage as N
from scipy.optimize import minimize
name, fs = sys.argv[1], sys.argv[2:]; n = name[-1]; H = 1024 / 1.1; S = Image.new('RGB', (1536, 512)); Q = []
for i, f in enumerate(fs):
    v = ('front', 'left', 'back')[i]; a = np.asarray(Image.open(f'part/hair/{f}.png').convert('RGB').resize((1024, 1024), Image.LANCZOS)).astype('f4'); aH = np.asarray(Image.open(f'part/hair/{f}.png').convert('RGB')).astype('f4'); g = np.asarray(Image.open(f'part/hair/g{n}_{v}.png').convert('RGB')).astype('f4').mean(2)
    u3 = N.uniform_filter(a, (3, 3, 1)); ch_ = N.binary_opening(np.ptp(u3, 2) > 20, iterations=2); hair = N.binary_opening((np.ptp(u3, 2) > 20) | (u3.min(2) > 172), iterations=2); hair = N.binary_closing(hair, iterations=3); hm = N.gaussian_filter((np.abs(g - 128) > 1.5).astype('f4'), 1); hm = N.binary_fill_holes(N.binary_closing(hm > .5, iterations=3)).astype('f4')
    L = a.mean(2); bg = np.median(L[:20]); d4 = lambda x: x[::4, ::4]; far = ~N.binary_dilation(ch_, iterations=8); A = d4(N.gaussian_filter(L - bg, 2)); W = d4(far); G = N.gaussian_filter(g - 128, 2)
    yy, xx = np.mgrid[0:1024:4, 0:1024:4]
    def T(q, im, o=1): s, dx, dy = q[0], q[1] * 100, q[2] * 100; return N.map_coordinates(im, [(yy - 512 - dy) / s + 512, (xx - 512 - dx) / s + 512], order=o, mode='nearest')
    def cost(q): return (np.abs(T(q, G) - A) * W).mean() / W.mean()
    r = min((minimize(cost, (s0, 0, y0), method='Nelder-Mead', options=dict(maxiter=160, initial_simplex=[(s0, 0, y0), (s0 + .05, 0, y0), (s0, .15, y0), (s0, 0, y0 + .15)])) for s0 in (1., .93) for y0 in (0, -.15)), key=lambda r: r.fun)
    s, dx, dy = r.x[0], r.x[1] * 100, r.x[2] * 100; yy, xx = np.mgrid[0:1024, 0:1024]; head = N.map_coordinates(hm, [(yy - 512 - dy) / s + 512, (xx - 512 - dx) / s + 512], order=1) > .5
    m = N.binary_fill_holes(hair | head) if False else hair | head; l, k = N.label(m); sz = N.sum(m, l, range(1, k + 1)); m = np.isin(l, [j + 1 for j, z in enumerate(sz) if z > 900]); m = N.gaussian_filter(N.binary_erosion(m, iterations=1).astype('f4'), .8)
    y, x = np.where(m > .5); b = (x.min(), y.min(), x.max() + 1, y.max() + 1); print(v, '머리 맞춤', r.x.round(3), '차이', round(r.fun, 2), '상자', b); Q.append((a * m[..., None], b, (s, dx, dy)))
k0 = H / max(Q[0][1][3] - Q[0][1][1], Q[0][1][2] - Q[0][1][0])
for i, (a, b, t) in enumerate(Q):
    k = k0 * (Q[0][1][3] - Q[0][1][1]) / (b[3] - b[1]); cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    hi = [Image.fromarray(c.clip(0, 255).astype('f4'), 'F').transform((2048, 2048), Image.AFFINE, (.5 / k, 0, cx - 512 / k, 0, .5 / k, cy - 512 / k), Image.BICUBIC) for c in np.moveaxis(a, -1, 0)]; ch = [np.asarray(c.resize((1024, 1024), Image.BOX)) for c in hi]; Image.fromarray(np.dstack([np.asarray(c) for c in hi]).clip(0, 255).round().astype('u1')).save(f'work/hi_{name}_{("front", "left", "back")[i]}.png', compress_level=2)
    q = Image.fromarray(np.dstack(ch).clip(0, 255).round().astype('u1')); q.save(f'work/in_{name}_{("front", "left", "back")[i]}.png'); S.paste(q.resize((512, 512)), (512 * i, 0)); print('배율', round(k, 3))
S.save(f'part/hair/in_view{n}.png')
