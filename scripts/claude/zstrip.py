"""headshot으로 찍은 그림을 한 줄씩 잇는다. 인자: 출력 이름들..."""
import sys
from PIL import Image
T = sys.argv[2:]; o = Image.new('RGB', (4 * 575, 1000 * len(T)), (228, 228, 232))
for j, t in enumerate(T):
    for r, k in enumerate('cg'):
        for i, w in enumerate(('front', 'quarter', 'side', 'back')): im = Image.open(f'work/s/{t}_z{k}_{w}.png').resize((575, 500), Image.LANCZOS); o.paste(im, (i * 575, j * 1000 + r * 500), im)
o.save(sys.argv[1])
