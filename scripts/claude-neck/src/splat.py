"""Front, side and back texel views of the original upper with each available texture."""
from common import *
from PIL import Image
U = load(PUB / 'models/upper.npz'); v, f, uv = U['v'], U['f'], U['uv']
T = {'raw': PUB / 'textures/upper.png', 'pal': PUB / 'textures/upper_palette.png', 'studio': REF / 'textures/upper_studio.png', 'G': REF / 'surface_G/upper.png'}
h = -v[:, 2]; k = (h[f].min(1) < 310) & (np.abs(v[f][:, :, 0] - 415).min(1) < 75); F = f[k]
n = 60; g = np.array([(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)]); W = np.c_[1 - g.sum(1), g]
P = np.einsum('kb,fbc->fkc', W, v[F]).reshape(-1, 3); Q = np.einsum('kb,fbc->fkc', W, uv[F]).reshape(-1, 2)
s = 6; H, X = 100 * s, 150 * s; rows = []
views = {'front': (P[:, 0] - 340, P[:, 1]), 'left': (P[:, 1] + 75, -P[:, 0]), 'back': (490 - P[:, 0], -P[:, 1])}
for name, p in T.items():
    im = np.asarray(Image.open(p).convert('RGB')); S = len(im); c = im[(Q[:, 1] * S).astype(int).clip(0, S - 1), (Q[:, 0] * S).astype(int).clip(0, S - 1)]; row = []
    for a, d in views.values():
        x, y = (a * s).astype(int), ((-P[:, 2] - 210) * s).astype(int); m = (x >= 0) & (x < X) & (y >= 0) & (y < H); o = np.argsort(-d[m]); I = np.full((H, X, 3), 128, 'u1'); I[y[m][o], x[m][o]] = c[m][o]; row.append(I)
    rows.append(np.hstack(row))
Image.fromarray(np.vstack(rows)).resize((X * 3 * 2 // 3, H * 4 * 2 // 3), 1).save(OUT / 'diag/upper_textures.jpg', quality=92)
