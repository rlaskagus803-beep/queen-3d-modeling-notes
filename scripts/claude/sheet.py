"""비교 그림 다섯 장을 만든다 (cmp.py와 qlook.py로 찍은 것 사용)"""
import pickle; from PIL import Image, ImageDraw, ImageFont
BG = (228, 227, 232); F = lambda s, b=1: ImageFont.truetype('C:/Windows/Fonts/malgun' + ('bd' if b else '') + '.ttf', s); p = 'work/p/'; art = Image.open('ref/queen_original.png').convert('RGB')
def cell(im, w, h, bg=BG):
    o = Image.new('RGB', (w, h), bg); im = im.convert('RGBA'); r = min(w / im.width, h / im.height); im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS); o.paste(im, ((w - im.width) // 2, (h - im.height) // 2), im); return o
def txt(d, x, y, s, f, c=(35, 32, 40), a='mm'): d.text((x, y), s, font=f, fill=c, anchor=a)
O = lambda n: Image.open(p + n + '.png')
# 1. 세 판 비교
W, H, HF, L, T, g = 1000, 1000, 1000, 130, 90, 10; cols = ['원화 (제작자 그림)', '챠라쿠루 v5', '이번 Pixal3D 판']; rows = [('앞', art, 'front', H), ('비스듬히', None, 'q', H), ('옆', 'work/in_full_left.png', 'side', H), ('뒤', 'work/in_full_back.png', 'back', H), ('얼굴', art.crop((308, 46, 538, 276)), 'face', HF), ('얼굴\n비스듬히', None, 'face35', HF)]
S = Image.new('RGB', (L + 3 * (W + g), T + sum(r[3] + g for r in rows)), 'white'); d = ImageDraw.Draw(S); y = T
for i, c in enumerate(cols): txt(d, L + i * (W + g) + W // 2, T // 2, c, F(38))
for nm, a, k, h in rows:
    d.multiline_text((L // 2, y + h // 2), nm, font=F(28), fill=(35, 32, 40), anchor='mm', align='center')
    if a is None: S.paste(Image.new('RGB', (W, h), (244, 243, 246)), (L, y)); txt(d, L + W // 2, y + h // 2, '원화에 없는 방향', F(28, 0), (150, 146, 155))
    else:
        im = Image.open(a).convert('RGB') if isinstance(a, str) else a
        if isinstance(a, str): im = im.crop(im.point(lambda v: 255 * (v > 12)).convert('L').getbbox()); im = im.resize((round(im.width * 975 / im.height), 975), Image.LANCZOS)
        if isinstance(a, str): q = Image.new('RGB', (W, h), (0, 0, 0)); q.paste(im, ((W - im.width) // 2, 14)); S.paste(q, (L, y))
        else: S.paste(cell(im, W, h, (12, 11, 12)), (L, y))
        if isinstance(a, str): d.multiline_text((L + 14, y + 12), '원화에 없어서\n새로 그린 그림', font=F(22, 0), fill=(190, 186, 195))
    S.paste(cell(O('ck_' + k), W, h), (L + W + g, y)); S.paste(cell(O('my_' + k), W, h), (L + 2 * (W + g), y)); y += h + g
S.save('out/왕비님_Pixal3D_v2_세판비교.png')
# 2. 원화와 크게 나란히
S = Image.new('RGB', (848 + 900 + 1240 + 20, 1310), 'white'); d = ImageDraw.Draw(S); S.paste(cell(art, 848, 1240, (20, 18, 20)), (0, 70)); S.paste(cell(O('my_front'), 900, 1240), (858, 70)); f1, f2 = art.crop((308, 46, 538, 276)).resize((615, 615), Image.LANCZOS), cell(O('my_face'), 615, 615); S.paste(f1, (1768, 70)); S.paste(f2, (1768 + 625, 70)); S.paste(cell(O('my_q'), 615, 615), (1768, 695)); S.paste(cell(O('my_back'), 615, 615), (2393, 695))
for x, s in ((424, '원화'), (1308, 'Pixal3D 판 (앞)'), (2075, '원화 얼굴'), (2700, 'Pixal3D 판 얼굴')): txt(d, x, 35, s, F(36))
S.save('out/왕비님_Pixal3D_v2_원화비교.png')
# 3. 부품
a = O('sp_0'); lb, yy = pickle.load(open(p + 'q_sp_l.pkl', 'rb')); s = a.width / 2420; S = Image.new('RGB', (a.width, a.height + 80), BG); S.paste(a, (0, 80), a); d = ImageDraw.Draw(S); txt(d, a.width // 2, 42, '부품을 따로 만들어 조립 (눈과 입만 두 배로 키워 보임)', F(38))
for nm, x, y in lb: txt(d, (x + 1210 - 1153) * s, (y + 790 - 745) * s + 80 + 26, nm, F(26))
S.crop((0, 0, S.width, round(1230 * s) + 60)).save('out/왕비님_Pixal3D_v2_부품.png')
# 4. 눈알 끼우기 전후
S = Image.new('RGB', (1810, 1880), 'white'); d = ImageDraw.Draw(S)
for i, (k, s) in enumerate((('e0', '눈알과 입을 끼우기 전'), ('e1', '눈알, 속눈썹, 눈썹, 입을 끼운 뒤'))): S.paste(cell(O(k + '_0'), 900, 900), (910 * i, 70)); S.paste(cell(O(k + '_35'), 900, 900), (910 * i, 980)); txt(d, 910 * i + 450, 35, s, F(36))
S.save('out/왕비님_Pixal3D_v2_눈끼우기전후.png')
# 5. 가장 큰 실패 전후
b = Image.open('out/왕비님_로컬3D_전신비교_1차.png').convert('RGB'); r = 3290 / 1023; c1 = b.crop(tuple(int(v * r) for v in (629, 28, 819, 248))); c2 = b.crop(tuple(int(v * r) for v in (629, 943, 819, 1114))); S = Image.new('RGB', (1810, 70 + 1000 + 10 + 810), 'white'); d = ImageDraw.Draw(S); S.paste(cell(c1, 900, 1000), (0, 70)); S.paste(cell(O('my_front'), 900, 1000), (910, 70)); S.paste(cell(c2, 900, 810), (0, 1080)); S.paste(cell(O('my_face'), 900, 810), (910, 1080)); txt(d, 450, 35, '전: 온몸을 한 번에 뽑은 것', F(36)); txt(d, 1360, 35, '뒤: 부품으로 나눠 조립한 것', F(36)); S.save('out/왕비님_Pixal3D_v2_실패전후.png')
