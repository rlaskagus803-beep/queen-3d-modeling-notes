"""python red_view.py <flat front render> <original art> <out npz> : 72p document p.33 item 8, brightness ranks of visible red cloth"""
import sys, numpy as np
from PIL import Image
a = np.asarray(Image.open(sys.argv[1]).convert('RGBA')).astype(float)
b = np.asarray(Image.open(sys.argv[2]).convert('RGB')).astype(float)
v, u = np.mgrid[:a.shape[0], :a.shape[1]]
S = 1.835 / a.shape[0] / (1.7 / 1216)
ax, az = 414.6 + (u - a.shape[1] / 2) * S, 607 + (v - a.shape[0] / 2) * S
bz, bx = np.mgrid[:b.shape[0], :b.shape[1]]
red = lambda c: (c[..., 0] > 30) & (c[..., 0] > 1.7 * c[..., 1]) & (c[..., 0] > 1.6 * c[..., 2]) & (c[..., 1] < 110)
Z = {'skirt': lambda x, z: (z > 500) & (z < 640) & (abs(x - 422) < 70), 'coat': lambda x, z: (z > 600) & (z < 1000) & (abs(x - 414.6) > 105)}
L = lambda c: c @ [.3, .55, .15]
out = {}
for k, f in Z.items():
    p = a[red(a[..., :3]) & (a[..., 3] > 250) & f(ax, az)][:, :3]
    q = b[red(b) & f(bx, bz)]
    p, q = p[np.argsort(L(p))], q[np.argsort(L(q))]
    out[k + '_l'] = np.maximum.accumulate([L(s).mean() for s in np.array_split(p, 26)]) + np.arange(26) * 1e-3
    out[k + '_c'] = np.array([s.mean(0) for s in np.array_split(q, 26)])
    print(k, len(p), len(q), out[k + '_c'][[0, 12, 25]].round())
np.savez(sys.argv[3], **out)
