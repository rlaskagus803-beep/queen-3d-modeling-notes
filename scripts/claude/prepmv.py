"""네 방향 그림을 검은 배경 1024로 맞춘다. 앞은 원화 그대로, 옆과 뒤는 새로 그린 그림. 키(왕관 끝부터 신발 바닥)를 원화에 맞춘다."""
import numpy as np
from PIL import Image
from scipy import ndimage as N
W = 'work/'; H = 1024 / 1.1
def cut(n):
    im = Image.open(W + f'out_{n}.png').convert('RGB'); a = np.asarray(im).astype('f4'); bg = (a.min(2) > 240) & (np.ptp(a, 2) < 12)
    l, k = N.label(bg); e = set(np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]])) - {0}; s = N.sum(bg, l, range(1, k + 1)); big = {i + 1 for i in np.where(s > 250)[0]}
    m = ~np.isin(l, list(e | big)); l, k = N.label(m); s = N.sum(m, l, range(1, k + 1)); m = np.isin(l, 1 + np.where(s > 400)[0]); return a, N.gaussian_filter(N.binary_erosion(m).astype('f4'), .7)
f = np.asarray(Image.open(W + 'queen_cut.png')).astype('f4'); V = {'front': (f[..., :3], f[..., 3] / 255), 'left': cut('left'), 'back': cut('back')}
S = Image.new('RGB', (4096, 1024))
for i, v in enumerate(('front', 'left', 'back', 'right')):
    a, m = V['left' if v == 'right' else v]; y, x = np.where(m > .5); y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1; k = H / (y1 - y0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ch = [Image.fromarray((np.clip(c, 0, 255)).astype('f4'), 'F').transform((2048, 2048), Image.AFFINE, (.5 / k, 0, cx - 512 / k, 0, .5 / k, cy - 512 / k), Image.BILINEAR).resize((1024, 1024), Image.BOX) for c in np.moveaxis(a * m[..., None], -1, 0)]
    q = Image.fromarray(np.dstack([np.asarray(c) for c in ch]).clip(0, 255).round().astype('u1')); q = q.transpose(Image.FLIP_LEFT_RIGHT) if v == 'right' else q
    q.save(W + f'in_full_{v}.png'); S.paste(q, (i * 1024, 0)); print(v, 'scale', round(k, 3), 'width', round((x1 - x0) * k), 'height', round((y1 - y0) * k))
S.resize((2048, 512), Image.LANCZOS).save(W + 'in_mv.png')
