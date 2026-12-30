"""python report_sheet.py <trial> : labelled before and after sheets, same camera and light."""
import sys
from common import *
from PIL import Image, ImageDraw, ImageFont
t = OUT / ('trial_' + sys.argv[1]) / 'qa'
F = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc' if Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc').exists() else '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc', 30, index=1)
s = 640
for name, views in [('정면_35도_옆', [('neck_0', '정면'), ('neck_35', '35도'), ('neck_90', '90도')]), ('위_아래_반대쪽', [('neck_above', '위에서'), ('neck_below', '아래에서'), ('neck_-35', '반대쪽 35도')])]:
    im = Image.new('RGB', (s * 6, 60 + (s + 0) * 3), (30, 30, 30))
    d = ImageDraw.Draw(im)
    for r, (m, ml) in enumerate([('clay', '단색'), ('flat', '기본색'), ('lit', '조명')]):
        for c, (v, vl) in enumerate(views):
            for k, (p, pl) in enumerate([(OUT / 'before_J', 'J판'), (t, '수정본')]):
                a = Image.open(p / f'{v}_{m}.png').convert('RGBA').resize((s, s), 1)
                b = Image.new('RGBA', a.size, (128, 128, 128, 255)); b.alpha_composite(a)
                x = (c * 2 + k) * s
                im.paste(b.convert('RGB'), (x, 60 + r * s))
                if r == 0:
                    d.text((x + 14, 10), f'{vl} · {pl}', font=F, fill=(255, 255, 255))
        d.text((12, 60 + r * s + 8), ml, font=F, fill=(20, 20, 20))
    for c in (2, 4):
        d.line([(c * s, 0), (c * s, im.height)], fill=(255, 255, 255), width=4)
    im.save(OUT / f'비교_{name}.jpg', quality=90)
