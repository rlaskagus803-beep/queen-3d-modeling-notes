"""마스크를 원화에 겹쳐서 본다. 뺀 곳은 초록색."""
import sys, numpy as np
from PIL import Image
o = Image.open('ref/queen_original.png').convert('RGB'); m = Image.open(sys.argv[1]).convert('L').resize(o.size)
a = np.asarray(o, 'f4'); k = np.asarray(m, 'f4')[..., None] / 255
b = np.clip(a * 1.0 + 25, 0, 255) * k + np.array([0, 200, 90], 'f4') * (1 - k)
im = Image.fromarray(b.astype('u1')); w, h = im.size
s = Image.new('RGB', (w * 2, h)); s.paste(im, (0, 0)); s.paste(m.convert('RGB'), (w, 0)); s.save(sys.argv[2])
print(o.size, 'bbox', m.point(lambda v: 255 * (v > 127)).getbbox())
