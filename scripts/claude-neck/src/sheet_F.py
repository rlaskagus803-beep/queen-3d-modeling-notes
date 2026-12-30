"""python sheet_F.py : E and F at the same camera and light."""
from common import *
from PIL import Image, ImageDraw, ImageFont
fp = next(p for p in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'] if Path(p).exists())
F = ImageFont.truetype(fp, 26, index=1)
s = 480
for name, views in [('F_목', [('neck_0', '정면'), ('neck_35', '35도'), ('neck_90', '90도'), ('neck_-70', '반대쪽 70도'), ('neck_below', '아래에서')]), ('F_부츠', [('boot_0', '정면'), ('boot_35', '35도 위'), ('boot_top', '위에서')])]:
    rows = [('clay', '단색'), ('flat', '기본색'), ('lit', '조명')]
    im = Image.new('RGB', (s * 2 * len(views), 48 + s * 3), (30, 30, 30))
    d = ImageDraw.Draw(im)
    for r, (m, ml) in enumerate(rows):
        for c, (v, vl) in enumerate(views):
            for k, (p, pl) in enumerate([(OUT / 'diag/qa_E_same_views', '수정본 E'), (OUT / 'trial_F/qa', '수정본 F')]):
                a = Image.open(p / f'{v}_{m}.png').convert('RGBA').resize((s, s), 1)
                b = Image.new('RGBA', a.size, (128, 128, 128, 255)); b.alpha_composite(a)
                x = (c * 2 + k) * s
                im.paste(b.convert('RGB'), (x, 48 + r * s))
                if r == 0:
                    d.text((x + 10, 6), f'{vl} · {pl}', font=F, fill=(255, 255, 255))
        d.text((10, 48 + r * s + 6), ml, font=F, fill=(20, 20, 20))
    for c in range(1, len(views)):
        d.line([(c * 2 * s, 0), (c * 2 * s, im.height)], fill=(255, 255, 255), width=4)
    im.save(OUT / f'비교_{name}.jpg', quality=90)
im = Image.new('RGB', (832 * 4, 1216 + 48), (30, 30, 30)); d = ImageDraw.Draw(im)
for i, (v, p, l) in enumerate([('full_0', 'diag/qa_E_same_views', '정면 · 수정본 E'), ('full_0', 'trial_F/qa', '정면 · 수정본 F'), ('full_35', 'diag/qa_E_same_views', '35도 · 수정본 E'), ('full_35', 'trial_F/qa', '35도 · 수정본 F')]):
    a = Image.open(OUT / p / f'{v}_lit.png').convert('RGBA'); b = Image.new('RGBA', a.size, (128, 128, 128, 255)); b.alpha_composite(a)
    im.paste(b.convert('RGB'), (i * 832, 48)); d.text((i * 832 + 10, 6), l, font=F, fill=(255, 255, 255))
im.save(OUT / '비교_F_전신.jpg', quality=90)
