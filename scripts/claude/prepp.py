"""부품 그림(회색 배경)을 검은 배경 1024로 맞춘다. 인자: 부품폴더 입력이름 [앞그림 옆그림 뒤그림]. 한 장이면 in_이름.png, 여러 장이면 in_이름_front/left/back.png. 위아래 끝을 같은 높이로 맞춘다."""
import sys, numpy as np
from PIL import Image
from scipy import ndimage as N
d, name, fs = sys.argv[1], sys.argv[2], sys.argv[3:]; S = Image.new('RGB', (1024 * len(fs), 1024)); H = 1024 / 1.1
def cut(p):
    a = np.asarray(Image.open(p).convert('RGB')).astype('f4'); b = np.r_[a[:6].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)]; c = np.median(b, 0)
    bg = np.abs(a - c).max(2) < 22; l, k = N.label(bg); e = set(np.unique(np.r_[l[0], l[:, 0], l[:, -1]])) - {0}; m = ~np.isin(l, list(e)); m = N.binary_opening(m, iterations=2); l, k = N.label(m); s = N.sum(m, l, range(1, k + 1)); m0 = l == 1 + int(np.argmax(s)); m = N.binary_fill_holes(m0)
    q = m & (np.abs(a - c).max(2) < 14); l, k = N.label(N.binary_opening(q, iterations=2)); s = N.sum(q, l, range(1, k + 1)) if k else []; m &= ~np.isin(l, [i + 1 for i, z in enumerate(s) if z > 300 and (d.endswith("crown") or np.where(l == i + 1)[0].mean() < .35 * a.shape[0])]) if d.split("/")[-1] in ("crown", "boot") else True  # 살 사이로 비치는 배경은 뚫는다
    return a, N.gaussian_filter(N.binary_erosion(m, iterations=2).astype('f4'), .8)
for i, f in enumerate(fs):
    a, m = cut(f'{d}/{f}.png'); y, x = np.where(m > .5); y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1; h0, k0 = (y1 - y0, H / max(y1 - y0, x1 - x0)) if i == 0 else (h0, k0); k = k0 * h0 / (y1 - y0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ch = [Image.fromarray(c.clip(0, 255).astype('f4'), 'F').transform((2048, 2048), Image.AFFINE, (.5 / k, 0, cx - 512 / k, 0, .5 / k, cy - 512 / k), Image.BICUBIC) for c in np.moveaxis(a * m[..., None], -1, 0)]; hi = ch; ch = [c.resize((1024, 1024), Image.BOX) for c in hi]
    q = Image.fromarray(np.dstack([np.asarray(c) for c in ch]).clip(0, 255).round().astype('u1')); v = ('front', 'left', 'back')[i]
    Image.fromarray(np.dstack([np.asarray(c) for c in hi]).clip(0, 255).round().astype('u1')).save(f'work/hi_{name}_{v}.png', compress_level=2)
    q.save(f'work/in_{name}.png' if len(fs) == 1 else f'work/in_{name}_{v}.png'); S.paste(q, (i * 1024, 0)); print(v, 'box', x0, y0, x1, y1, 'scale', round(k, 3))
S.resize((512 * len(fs), 512)).save(f'{d}/in_view.png')
