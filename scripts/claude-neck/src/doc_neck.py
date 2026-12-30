"""python doc_neck.py : variant A. Page 31 neck, head and upper as they were before the D-J reshaping."""
import json, shutil
from common import *
from PIL import Image
dst = OUT / 'surface_A'
dst.mkdir()
B = load(REF / 'surface_B/models/head.npz')
np.savez(dst / 'head.npz', **{k: B[k] for k in ['v', 'f', 'uv', 'normal']})
U = load(PUB / 'models/upper.npz')
np.savez(dst / 'upper.npz', **{k: U[k] for k in ['v', 'f', 'uv', 'normal']})
shutil.copyfile(REF / 'textures/upper_studio.png', dst / 'upper.png')
# colour: median of the bald head's own neck, same window as adjust.py
v, f, uv = B['v'], B['f'], B['uv']
t = np.asarray(Image.open(REF / 'surface_G/head.png').convert('RGB'))
S = len(t)
c, w = v[f].mean(1), uv[f].mean(1)
m = (-c[:, 2] >= 213) & (-c[:, 2] < 224) & (np.abs(c[:, 0] - 422.6) < 19)
rgb = np.median(t[(w[m, 1] * S).astype(int), (w[m, 0] * S).astype(int)], axis=0)
Image.fromarray(np.tile(rgb.round().astype('u1'), (16, 16, 1))).save(dst / 'neck.png')
n, P, N, T, F = 24, [], [], [], []
H = [213, 221, 232, 246, 264]
for j, (h, k, back) in enumerate(zip(H, [.9, .99, 1.03, 1.12, 1.25], [0, 0, 1.5, 3, 4.5])):
    for i in range(n + 1):
        a = 2 * np.pi * i / n
        P.append([422.6 + 19 * k * np.cos(a), -5.5 + back + 17 * k * np.sin(a), -h])
        q = np.array([17 * np.cos(a), 19 * np.sin(a), 0])
        N.append(q / np.linalg.norm(q))
        T.append([i / n, j / 4])
        if j and i < n:
            x = j * (n + 1) + i
            F += [(x, x + 1, x - n), (x, x - n, x - n - 1)]
np.savez(dst / 'neck.npz', v=np.array(P), f=np.array(F), uv=np.array(T), normal=np.array(N))
print('neck colour', rgb, 'samples', m.sum())
