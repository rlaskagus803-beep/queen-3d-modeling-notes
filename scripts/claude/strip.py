"""찍은 그림을 한 줄로 이어 확인용으로 본다. 인자: 출력 그림머리들..."""
import sys
from PIL import Image
rows = []
for t in sys.argv[2:]:
    for k in 'cg':
        ims = [Image.open(f'work/s/{t}_{k}_{x}.png') for x in ('front', 'quarter', 'side', 'back')]
        s = Image.new('RGB', (sum(i.width for i in ims), ims[0].height), (228, 228, 232)); x = 0
        for i in ims: s.paste(i, (x, 0), i); x += i.width
        rows.append(s)
W = max(r.width for r in rows); o = Image.new('RGB', (W, sum(r.height for r in rows)), 'white'); y = 0
for r in rows: o.paste(r, (0, y)); y += r.height
k = min(1, 2000 / max(o.size)); o.resize((round(o.width * k), round(o.height * k)), Image.LANCZOS).save(sys.argv[1])
