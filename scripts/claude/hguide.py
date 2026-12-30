"""머리카락 그림의 밑판. 지금 쓰는 민머리(M42s) 회색 사진을 원화와 같은 자리, 같은 크기로 놓고, 원화도 같은 틀로 자른다. part/hair/g{A,B}_{art,front,left,back}.png"""
from PIL import Image
G = (128, 128, 128); O = Image.open('work/queen_cut.png').convert('RGBA'); sx = O.width / 832; EX, EY, E = 422.6, 147.6, 65.; R = 295.  # 원화의 두 눈 가운데, 눈에서 턱까지 / 사진의 눈에서 턱까지
for n, S, dy in (('A', 320., 20.), ('B', 570., 20.)):
    k = 1024 / S; o = Image.new('RGB', (1024, 1024), G); x0 = EX - S / 2
    q = O.transform((1024, 1024), Image.AFFINE, (sx / k, 0, x0 * sx, 0, sx / k, dy * sx), Image.BICUBIC); o.paste(q, (0, 0), q); o.save(f'part/hair/g{n}_art.png')
    for v, cx, sh in (('front', 581, 0), ('left', 575, 0 if n == 'A' else -75), ('back', 1150 - 581, 0)):
        h = Image.open(f'work/s/M42s_zg_{"side" if v == "left" else v}.png').convert('RGBA'); s = E / R * k  # 사진 1픽셀 = s
        o = Image.new('RGB', (1024, 1024), G); tx, ty = 512 + sh * k, (EY - dy) * k; q = h.transform((1024, 1024), Image.AFFINE, (1 / s, 0, cx - tx / s, 0, 1 / s, 487 - ty / s), Image.BICUBIC); o.paste(q, (0, 0), q); o.save(f'part/hair/g{n}_{v}.png')
s = Image.new('RGB', (2048, 1024))
for j, n in enumerate('AB'):
    for i, v in enumerate(('art', 'front', 'left', 'back')): s.paste(Image.open(f'part/hair/g{n}_{v}.png').resize((512, 512)), (i * 512, j * 512))
s.save('part/hair/g.png')
