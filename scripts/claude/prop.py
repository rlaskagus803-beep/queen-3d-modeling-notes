"""앞모습을 원화와 같은 키로 겹쳐서 비율을 본다. 인자: 출력 그림머리=발바닥보정(0부터 1, 앞 신발 바닥이 전체 높이에서 어디인지) ..."""
import sys, numpy as np
from PIL import Image, ImageDraw
c = Image.open('work/queen_cut.png'); H = 1100; k = H / 1216; o = c.resize((round(832 * k), H), Image.LANCZOS); W = 900
base = Image.new('RGBA', (W, H + 60), (255, 255, 255, 255)); base.paste(o, (round(W / 2 - 413 * k), 20), o); out = [base]
for a in sys.argv[2:]:
    t, f = a.split('='); i = Image.open(f'work/s/{t}_c_front.png'); al = np.asarray(i)[..., 3] > 128; y, x = np.where(al); y0, y1 = y.min(), y.min() + (y.max() + 1 - y.min()) * float(f); q = H / (y1 - y0); j = i.resize((round(i.width * q), round(i.height * q)), Image.LANCZOS)
    b = Image.new('RGBA', (W, H + 60), (255, 255, 255, 255)); b.paste(j, (round(W / 2 - (x.min() + x.max()) / 2 * q), round(20 - y0 * q)), j); out.append(b); out.append(Image.blend(base, b, .5))
S = Image.new('RGB', (W * len(out), H + 60), 'white'); d = ImageDraw.Draw(S)
for n, i in enumerate(out): S.paste(i.convert('RGB'), (n * W, 0))
for y in range(20, H + 21, 110): d.line((0, y, S.width, y), (0, 160, 220), 1)
S.save(sys.argv[1]); print(S.size)
