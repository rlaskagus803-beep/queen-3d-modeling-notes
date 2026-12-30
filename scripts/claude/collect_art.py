"""세 시안에 쓴 원화를 out/세시안_원화 폴더로 복사하고 모음 그림을 만든다. 원본은 읽기만 하고, 이미 있는 파일은 덮어쓰지 않는다."""
import shutil, os, hashlib, sys
from PIL import Image, ImageDraw, ImageFont
R = 'D:/ai-tools/queen-local3d-1229/'; O = R + 'out/세시안_원화/'; C = 'D:/ai-tools/charakuru-data/characters/c_93fv6hk9/'; W = 'D:/ai-tools/charakuru-rose-1228/work/'; I = 'D:/ai-tools/comfy-base/input/queen3d_'
A, B, D = '1_챠라쿠루/', '2_Pixal3D_통짜/', '3_Pixal3D_파츠판/'; IN, REF, SRC = '실제로_넣은_그림/', '참고만_한_그림/', '바탕_지우기_전_원본/'
v4 = (('front', '앞'), ('left', '왼쪽'), ('right', '오른쪽'), ('back', '뒤')); v3 = (('front', '앞'), ('left', '왼쪽'), ('back', '뒤')); L = []; add = lambda s, d: L.append((s, d))
add(R + 'ref/queen_original.png', '0_맨_처음_전신_원화.png')
for p, k in (('head', '머리'), ('body', '몸')): [add(W + f'final/{p}-{e}.png', A + IN + f'모양_{k}_{h}.png') for e, h in v4]
for p, k in (('head', '얼굴'), ('hair', '머리카락'), ('upper_body', '상반신'), ('lower_body', '코트와치마와장화'), ('accessories', '왕관')): [add(W + f'tex/fit-{p}-{e}.png', A + IN + f'색_{k}_{h}.png') for e, h in (('front', '앞'), ('back', '뒤'))]
add(R + 'ref/queen_original.png', A + REF + '전신_원화.png'); [add(W + f'final/view-{e}.png', A + REF + f'전신_{h}.png') for e, h in (('front', '앞'), ('side', '옆'), ('back', '뒤'))]
PB = (('body', '몸과코트와치마와장화', 'body', ('out_front', 'out_left', 'out_back')), ('torso', '상체', 'torso', ('cut_front', 'cut_left', 'cut_back')), ('headM', '얼굴과머리통', 'head', ('out_front', 'out_leftw', 'out_back')), ('hairA', '앞머리', 'hair', ('oA_front', 'oA_left', 'oA_back')), ('hairB', '뒷머리', 'hair', ('oB_front', 'oB_left@2', 'oB_back')), ('bun', '올림머리', 'bun', ('out_front', 'out_left', 'out_back')), ('hand', '장갑손', 'hand', ('out_front', 'out_left', 'out_back')))
for n, k, d, fs in PB:
    for (e, h), f in zip(v3, fs): add(I + f'{n}_{e}.png', B + IN + f'{k}_{h}.png'); add(R + f'part/{d}/{f}.png', B + SRC + f'{k}_{h}.png')
add(I + 'crown.png', B + IN + '왕관_앞.png'); add(R + 'part/crown/out_front.png', B + SRC + '왕관_앞.png'); add(R + 'ref/queen_original.png', B + IN + '색_맞추기_전신_원화.png')
PD = (('fhair', '뒷머리', 'hair_2'), ('ftop', '상체', 'top_3'), ('fcoat', '코트', 'coat_2'), ('fskirt', '붉은치마', 'skirt_3'), ('fsleeve', '소매', 'sleeve_2'), ('flapel', '옷깃', 'lapel_2'), ('flegs', '다리와레깅스', 'legs_3'), ('fboot', '장화', 'boot_2'))
for n, k, f in PD: [add(I + f'{n}_{e}.png', D + IN + f'{k}_{h}.png') for e, h in v3]; add(R + f'flow/{f}.png', D + '플로우_원본/' + f'{k}.png')
KEEP = (('headM', '얼굴과머리통'), ('hairA', '앞머리'), ('hand', '장갑손'), ('torso', '장미가_붙은_상체'))
for n, k in KEEP: [add(I + f'{n}_{e}.png', D + '통짜에서_이어받은_부품/' + f'{k}_{h}.png') for e, h in v3]
add(I + 'crown.png', D + '통짜에서_이어받은_부품/왕관_앞.png'); add(R + 'ref/queen_original.png', D + IN + '색_맞추기_전신_원화.png')
[add(I + f'fbun_{e}.png', D + 'v4에서_빠진_올림머리/' + f'올림머리_{h}.png') for e, h in v3]
miss = [s for s, _ in L if not os.path.exists(s)]; print('못 찾은 파일', miss); sha = lambda p: hashlib.sha1(open(p, 'rb').read()).hexdigest(); bad = 0
for s, d in L:
    os.makedirs(os.path.dirname(O + d), exist_ok=True)
    if s in miss: continue
    if not os.path.exists(O + d): shutil.copy2(s, O + d)
    bad += sha(s) != sha(O + d)
print('복사', len(L) - len(miss), '다른 파일', bad, '크기 MB', round(sum(os.path.getsize(O + d) for s, d in L if s not in miss) / 2 ** 20, 1))
# 모음 그림
F = lambda z, b=True: ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf' if b else 'C:/Windows/Fonts/malgun.ttf', z); T, G, N = 210, 8, 12; X0 = 40; WD = X0 * 2 + N * T + (N - 1) * G; S = Image.new('RGB', (WD, 4200), '#f4f2f6'); q = ImageDraw.Draw(S); y = 30
def cell(p, x, y, dim=False):
    im = Image.open(O + p).convert('RGB'); im.thumbnail((T, T), Image.LANCZOS); c = Image.new('RGB', (T, T), im.getpixel((1, 1))); c.paste(im, ((T - im.width) // 2, (T - im.height) // 2)); S.paste(c, (x, y))
    if dim: q.rectangle((x, y, x + T - 1, y + T - 1), outline='#9b93a5', width=4)
def head(t, s): global y; q.rectangle((X0, y, WD - X0, y + 62), fill='#7c1d33'); q.text((X0 + 18, y + 9), t, font=F(30), fill='#fff'); q.text((X0 + 40 + q.textlength(t, font=F(30)), y + 19), s, font=F(20, False), fill='#f3dfe4'); y += 76
def row(groups, dim=False):
    """groups: [(이름, [그림들])]"""
    global y; x = X0
    for t, ps in groups:
        q.text((x + 2, y), t, font=F(19), fill='#5b5563' if dim else '#26222b')
        for p in ps: cell(p, x, y + 30, dim); x += T + G
    y += 30 + T + 16
def note(t): global y; q.text((X0, y), t, font=F(21), fill='#7c1d33'); y += 36
NM = dict(몸과코트와치마와장화='몸, 코트, 치마, 장화', 얼굴과머리통='얼굴', 붉은치마='붉은 치마', 장갑손='장갑 손', 다리와레깅스='다리, 레깅스'); tri = lambda d, k: (NM.get(k, k), [d + f'{k}_{h}.png' for h in ('앞', '왼쪽', '뒤')])
q.text((X0, y), '왕비님 세 시안에 쓴 원화 모음', font=F(38), fill='#26222b'); q.text((X0, y + 58), '맨 위는 세 시안이 모두 시작한 전신 원화. 회색 테두리는 3D에 넣지 않고 참고만 한 그림.', font=F(21, False), fill='#5b5563'); y += 100
im = Image.open(O + '0_맨_처음_전신_원화.png').convert('RGB'); im.thumbnail((420, 420), Image.LANCZOS); S.paste(im, ((WD - im.width) // 2, y)); y += im.height + 24
head('1. 챠라쿠루 v5', '원화를 보고 새로 그린 그림 18장을 넣음'); note('모양을 만들 때 넣은 8장'); row([('머리: 앞, 왼쪽, 오른쪽, 뒤', [A + IN + f'모양_머리_{h}.png' for _, h in v4]), ('몸: 앞, 왼쪽, 오른쪽, 뒤', [A + IN + f'모양_몸_{h}.png' for _, h in v4])])
note('색을 입힐 때 넣은 10장(앞, 뒤)'); row([(t, [A + IN + f'색_{k}_{h}.png' for h in ('앞', '뒤')]) for t, k in (('얼굴', '얼굴'), ('머리카락', '머리카락'), ('상반신', '상반신'), ('코트, 치마, 장화', '코트와치마와장화'), ('왕관', '왕관'))])
note('참고만 한 그림'); row([('원화', [A + REF + '전신_원화.png']), ('전신: 앞, 옆, 뒤', [A + REF + f'전신_{h}.png' for h in ('앞', '옆', '뒤')])], True); y += 14
head('2. Pixal3D 통짜 v4', '부품 그림 22장을 Pixal3D에 넣고, 색은 전신 원화에 맞춤'); row([tri(B + IN, k) for k in ('몸과코트와치마와장화', '상체', '얼굴과머리통', '앞머리')]); row([tri(B + IN, k) for k in ('뒷머리', '올림머리', '장갑손')] + [('왕관', [B + IN + '왕관_앞.png'])]); y += 14
head('3. Pixal3D 파츠판 v4', '구글 플로우로 뽑은 파츠 그림 24장을 Pixal3D에 넣고, 색은 전신 원화에 맞춤'); row([tri(D + IN, k) for k in ('뒷머리', '상체', '코트', '붉은치마')]); row([tri(D + IN, k) for k in ('소매', '옷깃', '다리와레깅스', '장화')])
note('통짜 부품을 이어받아 쓴 것의 그림(얼굴, 앞머리, 장갑 손, 왕관, 장미)'); row([tri(D + '통짜에서_이어받은_부품/', k) for k in ('얼굴과머리통', '앞머리', '장갑손')] + [('왕관', [D + '통짜에서_이어받은_부품/왕관_앞.png']), ('장미(상체에서)', [D + '통짜에서_이어받은_부품/장미가_붙은_상체_앞.png'])])
note('파츠판 v1–v3에만 쓰고 v4에서는 빠진 것'); row([tri(D + 'v4에서_빠진_올림머리/', '올림머리')], True)
S = S.crop((0, 0, WD, y + 20)); p = R + 'out/왕비님_세시안_원화_모음.png'; S.save(p, optimize=True); print(S.size, os.path.getsize(p) // 1024, 'KB')
open(O + '안내.txt', 'w', encoding='utf-8-sig').write('''왕비님 세 시안에 쓴 원화 (2026-12-29 복사, 원본은 그대로)

0_맨_처음_전신_원화.png
  세 시안이 모두 시작한 전신 원화.

1_챠라쿠루 (v5)
  실제로_넣은_그림: 모양을 만들 때 넣은 8장(머리와 몸, 네 방향)과 색을 입힐 때 넣은 10장(다섯 부위, 앞뒤).
  참고만_한_그림: 전신 원화와 전신 세 방향 그림. 3D에는 넣지 않고 그림을 그리거나 위치를 맞출 때 봤다.

2_Pixal3D_통짜 (v4)
  실제로_넣은_그림: Pixal3D에 넣은 22장(검은 바탕). 전신 원화는 Pixal3D에는 넣지 않고 색을 맞출 때 썼다.
  바탕_지우기_전_원본: 위 그림의 바탕을 지우기 전 그림.

3_Pixal3D_파츠판 (v4)
  실제로_넣은_그림: Pixal3D에 넣은 24장(검은 바탕). 전신 원화는 색을 맞출 때 썼다.
    다리는 플로우 그림의 반바지를 무늬 없는 검정으로 다시 칠해서 넣었다.
  플로우_원본: 구글 플로우에서 받은 그대로인 그림 8장. 한 장에 세 방향이 들어 있다.
  통짜에서_이어받은_부품: 새로 뽑지 않고 통짜 모형에서 가져온 얼굴, 앞머리, 장갑 손, 왕관, 장미의 그림.
  v4에서_빠진_올림머리: 파츠판 v1부터 v3까지 쓴 그림. v4의 올림머리는 코드로 만들었다.

파츠판 v4의 정수리, 올림머리, 앞 컬, 진주, 단추, 귀걸이, 펜던트, 목은 코드로 만든 모양이라 넣은 그림이 없다.
''')
