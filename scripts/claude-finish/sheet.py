"""python sheet.py out.jpg height file file ... ('+' starts a new row)"""
import sys
from PIL import Image
out, h, rows = sys.argv[1], int(sys.argv[2]), [[]]
for f in sys.argv[3:]:
    if f == '+': rows.append([]); continue
    im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (46, 48, 60, 255)); bg.alpha_composite(im)
    rows[-1].append(bg.convert('RGB').resize((round(im.width * h / im.height), h), Image.LANCZOS))
W = max(sum(i.width for i in r) for r in rows); S = Image.new('RGB', (W, h * len(rows)))
for y, r in enumerate(rows):
    x = 0
    for i in r: S.paste(i, (x, y * h)); x += i.width
S.save(out, quality=92)
