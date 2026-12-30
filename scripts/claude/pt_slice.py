"""파츠를 가로로 잘라 본 그림. 인자: 출력 이름들.. (work/f/이름_dense.npz)"""
import sys, numpy as np; from PIL import Image, ImageDraw
out, *ns = sys.argv[1:]; o = Image.new('RGB', (5 * 420, 420 * len(ns)), 'white'); d = ImageDraw.Draw(o)
for r, n in enumerate(ns):
    D = np.load(f'work/f/{n}_dense.npz'); v, c = D['v'], np.clip(D['c'], 0, 1) ** (1 / 2.2); z0, z1 = v[:, 2].min(), v[:, 2].max()
    for i, t in enumerate((.92, .7, .5, .25, .06)):
        z = z0 + (z1 - z0) * t; m = np.abs(v[:, 2] - z) < 2.5; p = v[m, :2]; q = c[m]; s = 400 / 1000
        for (x, y), k in zip(p, q): X, Y = i * 420 + 210 + x * s, r * 420 + 210 + y * s; d.rectangle((X, Y, X + 1, Y + 1), fill=tuple((k * 255).astype(int)))
        d.text((i * 420 + 5, r * 420 + 5), f'{n} z={t}', fill='black')
o.save(out)
