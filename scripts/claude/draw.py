"""제작자의 원화 한 장에서 옆과 뒤 그림을 새로 그린다(구독 그림 기능). 챠라쿠루 쪽 그림은 쓰지 않는다. 인자: 이름들(left, back)."""
import json, sys, time
from pathlib import Path
from PIL import Image
R = Path(r'D:\ai-tools\queen-local3d-1229'); W = R / 'work'; K = Path(r'D:\ai-tools\char-turntable\skill\anime-char-sheet')
sys.path.insert(0, str(K / 'scripts')); sys.dont_write_bytecode = True
import gpt_sub
cfg = json.loads((K / 'config.json').read_text('utf-8'))['gpt']['subscription']
c = Image.open(W / 'queen_cut.png'); k = 1400 / c.height; c2 = c.resize((round(c.width * k), 1400), Image.LANCZOS); pos = (512 - round((57 + 769) / 2 * k), 68)
g = Image.new('RGB', (1024, 1536), 'white'); g.paste(c2, pos, c2); g.save(W / 'guide_front.png')
s = Image.new('RGB', (1024, 1536), 'white'); s.paste((150, 120, 130), (*pos, pos[0] + c2.width, pos[1] + 1400), c2.getchannel('A').point(lambda v: 255 * (v > 127))); s.transpose(Image.FLIP_LEFT_RIGHT).save(W / 'guide_back.png')
END = '\nSame rendering style as the character art: smooth glossy anime figure shading. Soft even lighting, plain pure white background, no floor, no shadow on the background, no text. Full body from the crown to the boots, nothing cropped. Orthographic, camera at waist height, vertical 2:3 picture.\n'
J = {
 'left': (['guide_front'], 'The image shows an adult fantasy queen character from the front. Draw the SAME character standing in the SAME pose, seen from the exact SIDE, turned 90 degrees so that she faces the LEFT edge of the picture: a true profile, only one eye visible. Same height, same crown top and same boot soles position in the frame, same body proportions as in the front picture, neither slimmer nor fuller. '
   'Keep every design element: gold crown, blond hair with the big shell-shaped side bun with pearl strings over the ear, a wavy front lock ending in a small pink spiral curl, very long hair falling down the back that becomes huge drill-shaped spiral curls, blond turning to pink at the ends, reaching the hips; black collar with a red rose; off-shoulder long black coat with gold trim worn low on the arms, black long gloves with gold cuffs, arms hanging down and slightly away from the body with open hands; red dress front, dark red coat side panel, red train trailing on the floor behind; black laced boots with thick soles. '),
 'back': (['guide_back', 'out_left'], 'The first image is the flat silhouette of a character seen from BEHIND. Turn this flat area into the finished BACK view. Keep the outer silhouette, size and position EXACTLY as in the first image. No face, no chest, no front of the dress, no lacing, no rose: this is the back. The second image shows the same character from the side: match its colors, materials and details. '
   'From top to bottom: gold crown seen from behind; smooth blond back of the head with a soft center parting; two big shell-shaped side buns with pearl strings; long blond hair covering the whole back down to the hips, made of FIVE big drill-shaped spiral curls side by side, blond turning to pink at the lower ends, the outer two at the arms as in the silhouette; the long black coat worn off the shoulders with gold trim, black sleeves with gold cuffs, black gloves; below the hair the black coat skirt with broad vertical folds, dark red panels at both sides, gold hem line; red ruffled train on the floor beneath it; the heels of the black boots just visible. '),
}
for name in sys.argv[1:]:
    base = name.split('@')[0]; refs, P = J[base]; out = W / f'out_{name}.png'
    if out.exists(): print(name, '이미 있음'); continue
    ok, say = gpt_sub.state(cfg['full_percent'])
    if not ok: print(name, say); break
    t = time.time(); print(name, gpt_sub.draw(cfg, P + END, [W / f'{r}.png' for r in refs], '1024x1536', out, R / f'log/draw_{name}.txt'), f'{time.time() - t:.0f}초', say, flush=True)
