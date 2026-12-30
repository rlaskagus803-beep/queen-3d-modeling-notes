"""얼굴 비교표. 눈에서 턱까지 길이가 같게 맞춰 자른다. 인자: 출력 새머리통이름"""
import sys
from PIL import Image, ImageDraw, ImageFont
BG = (228, 228, 232); F = lambda s, b=1: ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf' if b else 'C:/Windows/Fonts/malgun.ttf', s)
CW, RH, GAP, LEFT, TOP = 680, 567, 16, 120, 84; C = 'ref/charakuru_first/'; M = 'work/s/pixalmv_full_42_1024_'; N = f'work/s/{sys.argv[2]}_z'
def cut(f, x, y, E):
    im = Image.open(f).convert('RGBA'); w, h = 3.3 * E, 2.75 * E; k = RH / h; q = im.transform((CW * 2, RH * 2), Image.AFFINE, (w / CW / 2, 0, x - w / 2, 0, h / RH / 2, y - 1.25 * E), Image.BICUBIC).resize((CW, RH), Image.LANCZOS); o = Image.new('RGB', (CW, RH), BG); o.paste(q, (0, 0), q); return o
cols = [('원화 (제작자 그림)', [('ref/queen_original.png', 422.6, 147.6, 65), None, None, None]), ('챠라쿠루 첫 판', [(C + 'c_face.png', 562, 463, 142), (C + 'c_face35.png', 400, 458, 142), (C + 'c_left.png', 560, 223, 64), (C + 'g_front.png', 550, 214, 60)]),
        ('Pixal3D 전신으로 뽑은 얼굴', [(M + 'c_ffront.png', 492, 431, 186), (M + 'c_fquarter.png', 320, 431, 186), (M + 'c_fside.png', 230, 431, 186), (M + 'g_ffront.png', 492, 431, 186)]), ('Pixal3D 머리통만 뽑은 얼굴', [(N + 'c_front.png', 581, 487, 295), (N + 'c_quarter.png', 500, 487, 295), (N + 'c_side.png', 480, 487, 295), (N + 'g_front.png', 581, 487, 295)])]
rows = ['앞', '비스듬히', '옆', '색 뺀\n모형']; S = Image.new('RGB', (LEFT + 4 * (CW + GAP), TOP + 4 * (RH + GAP)), 'white'); d = ImageDraw.Draw(S)
for i, (n, v) in enumerate(cols):
    x = LEFT + i * (CW + GAP); d.text((x + CW / 2, TOP / 2), n, (30, 30, 34), F(36), 'mm')
    for j, q in enumerate(v):
        y = TOP + j * (RH + GAP)
        if i == 0: d.multiline_text((LEFT / 2, y + RH / 2), rows[j], (30, 30, 34), F(26), 'mm', align='center')
        if q is None: d.rectangle((x, y, x + CW, y + RH), (244, 244, 246)); d.text((x + CW / 2, y + RH / 2), '원화에 없는 방향' if j < 3 else '', (150, 150, 156), F(28, 0), 'mm')
        else: S.paste(cut(*q), (x, y))
S.save(sys.argv[1]); print(S.size); S.resize((S.width // 2, S.height // 2), Image.LANCZOS).save('part/head/fs.png')
