"""머리 비교표. 인자: 출력 이름=그림머리 ..."""
import sys
from PIL import Image, ImageDraw, ImageFont
BG = (228, 228, 232); F = lambda s, b=1: ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf' if b else 'C:/Windows/Fonts/malgun.ttf', s)
CW, RH, GAP, LEFT, TOP = 690, 600, 16, 110, 84; C = 'ref/charakuru_first/'
def fit(im):
    im = im.convert('RGBA'); k = min(CW / im.width, RH / im.height); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS); o = Image.new('RGB', (CW, RH), BG); o.paste(im, ((CW - im.width) // 2, (RH - im.height) // 2), im); return o
op = Image.open; org = op('ref/queen_original.png').convert('RGB').crop((416 - 151, 0, 416 + 151, 262))
ch = [op(C + 'c_face.png').crop((90, 10, 1035, 832)), op(C + 'c_face35.png').crop((90, 10, 1035, 832)), op(C + 'c_left.png').crop((675 - 190, 18, 675 + 190, 348)), op(C + 'c_back.png').crop((675 - 190, 18, 675 + 190, 348)), op(C + 'g_front.png').crop((550 - 178, 18, 550 + 178, 328))]
items = [x.split('=') for x in sys.argv[2:]]
cols = [('원화 (제작자 그림)', [org] + [None] * 4), ('챠라쿠루 첫 판', ch)] + [(n, [op(f'work/s/{t}_z{k}.png') for k in ('c_front', 'c_quarter', 'c_side', 'c_back', 'g_front')]) for n, t in items]
rows = ['앞', '비스듬히', '옆', '뒤', '색 뺀\n모형']; S = Image.new('RGB', (LEFT + len(cols) * (CW + GAP), TOP + len(rows) * (RH + GAP)), 'white'); d = ImageDraw.Draw(S)
for i, (n, v) in enumerate(cols):
    x = LEFT + i * (CW + GAP); d.text((x + CW / 2, TOP / 2), n, (30, 30, 34), F(36), 'mm')
    for j, q in enumerate(v):
        y = TOP + j * (RH + GAP)
        if i == 0: d.multiline_text((LEFT / 2, y + RH / 2), rows[j], (30, 30, 34), F(24), 'mm', align='center')
        if q is None: d.rectangle((x, y, x + CW, y + RH), (244, 244, 246)); d.text((x + CW / 2, y + RH / 2), '원화에 없는 방향' if j < 4 else '', (150, 150, 156), F(26, 0), 'mm')
        else: S.paste(fit(q), (x, y))
S.save(sys.argv[1]); print(S.size)
