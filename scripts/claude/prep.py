"""원화와 마스크로 입력 그림(검은 배경 1024 정사각형)을 만든다. full: 전신, head: 머리만 확대(목깃 아래는 뺌)."""
import numpy as np
from PIL import Image
o = Image.open('ref/queen_original.png').convert('RGB'); m = Image.open('work/mask_raw.png').convert('L').resize(o.size)
r = o.convert('RGBA'); r.putalpha(m); r.save('work/queen_cut.png')
def sq(box, pad, name, cut=None):
    x0, y0, x1, y1 = box; s = max(x1 - x0, y1 - y0) * pad; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a = np.asarray(r, 'f4') / 255; pm = np.dstack([a[..., :3] * a[..., 3:], a[..., 3]])
    if cut: pm[cut:] = 0  # 목깃 아래는 뺀다
    big = Image.fromarray((pm * 255).round().astype('u1'), 'RGBA')
    q = big.transform((2048, 2048), Image.AFFINE, (s / 2048, 0, cx - s / 2, 0, s / 2048, cy - s / 2), Image.BICUBIC).resize((1024, 1024), Image.LANCZOS)
    f = np.asarray(q)[..., :3].copy()
    if cut: f[int((cut - cy + s / 2) * 1024 / s) - 3:] = 0
    Image.fromarray(f).save(f'work/in_{name}.png'); print(name, box, 'scale', 1024 / s)
bb = m.point(lambda v: 255 * (v > 127)).getbbox()
sq(bb, 1.1, 'full')
sq((225, 0, 607, 262), 1.1, 'head', 262)
