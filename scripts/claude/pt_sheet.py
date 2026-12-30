"""뽑은 파츠의 앞, 비스듬히, 옆, 뒤 그림을 한 장으로. 인자: 출력 이름들(예: ftop_11)"""
import sys; from PIL import Image, ImageDraw
out, *ns = sys.argv[1:]; K = 460; o = Image.new('RGB', (4 * K, 2 * K * len(ns)), (90, 90, 96)); d = ImageDraw.Draw(o)
for r, n in enumerate(ns):
    for j, k in enumerate('cg'):
        for i, q in enumerate(('front', 'quarter', 'side', 'back')): im = Image.open(f'work/s/pixalmv_{n}_1536_{k}_{q}.png').convert('RGBA'); im.thumbnail((K, K)); o.paste(im, (i * K + (K - im.width) // 2, (r * 2 + j) * K), im)
    d.text((6, r * 2 * K + 6), n, fill='white')
o.save(out)
