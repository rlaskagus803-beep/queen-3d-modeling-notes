"""before / after sheets, same camera"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
B, A, O = Path('../before_K'), Path('../Queen_Finish_final/qa'), Path('../Queen_Finish_final')
F = ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf', 26)
def pic(p, h):
    im = Image.open(p).convert('RGBA'); g = Image.new('RGBA', im.size, (46, 48, 60, 255)); g.alpha_composite(im)
    return g.convert('RGB').resize((round(im.width * h / im.height), h), Image.LANCZOS)
def sheet(name, cells, cols, h):
    ims = [(t, pic(p, h)) for t, p in cells]; w = max(i.width for _, i in ims); rows = -(-len(ims) // cols)
    S = Image.new('RGB', (w * cols, (h + 40) * rows), (24, 25, 32)); d = ImageDraw.Draw(S)
    for k, (t, i) in enumerate(ims):
        x, y = k % cols * w, k // cols * (h + 40); S.paste(i, (x, y + 40)); d.text((x + 12, y + 3), t, font=F, fill='white')
    S.save(O / name, quality=92)
def pair(v, m, t): return [(f'{t} · 마감 전 K', B / f'{v}_{m}.png'), (f'{t} · 마감 후', A / f'{v}_{m}.png')]
sheet('01_전신_전후_기본색.jpg', pair('full_0', 'flat', '정면') + pair('full_35', 'flat', '35도') + pair('full_90', 'flat', '90도') + pair('full_180', 'flat', '뒷면'), 4, 1000)
sheet('02_얼굴과목_전후_기본색.jpg', pair('face_0', 'flat', '얼굴') + pair('face_35', 'flat', '얼굴 35도') + pair('neck_0', 'flat', '목') + pair('neck_35', 'flat', '목 35도'), 4, 640)
sheet('03_옷_전후_기본색.jpg', pair('bust_0', 'flat', '상체') + pair('bust_35', 'flat', '상체 35도') + pair('waist_0', 'flat', '허리') + pair('skirt_0', 'flat', '치마'), 4, 640)
sheet('04_조명_전후.jpg', pair('full_0', 'lit', '전신') + pair('face_0', 'lit', '얼굴') + pair('neck_0', 'lit', '목') + pair('bust_0', 'lit', '상체'), 4, 640)
sheet('05_단색_전후_형상은그대로.jpg', pair('neck_0', 'clay', '목') + pair('neck_35', 'clay', '목 35도') + pair('waist_0', 'clay', '허리') + pair('skirt_0', 'clay', '치마'), 4, 640)
sheet('00_한눈에.jpg', pair('full_0', 'lit', '')[:1] and [('마감 전 K (원래 조명)', B / 'full_0_lit.png'), ('마감 후 (빛 계산 없음)', A / 'full_0_flat.png'), ('마감 전 K', B / 'face_0_lit.png'), ('마감 후', A / 'face_0_flat.png')], 4, 1000)
