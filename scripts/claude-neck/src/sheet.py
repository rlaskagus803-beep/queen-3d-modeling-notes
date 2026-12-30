"""python sheet.py out.png dirA dirB ... -- views -- modes : rows are view+mode, columns are dirs"""
import sys
from PIL import Image
out, rest = sys.argv[1], ' '.join(sys.argv[2:]).split(' -- ')
dirs, views, modes = [r.split() for r in rest]
s = 560
im = Image.new('RGB', (s * len(views) , s * len(modes) * len(dirs)), (128, 128, 128))
for r, (m, d) in enumerate((m, d) for m in modes for d in dirs):
    for c, v in enumerate(views):
        i = Image.open(f'{d}/{v}_{m}.png').convert('RGBA').resize((s, s), 1)
        im.paste(i, (c * s, r * s), i)
im.save(out, quality=92)
