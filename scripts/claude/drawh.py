"""머리통(민머리) 그림을 원화에서 새로 그린다(구독 그림 기능, 추가 요금 없음). 인자: front left back (@표시를 붙이면 다른 판)"""
import json, sys, time
from pathlib import Path
R = Path(r'D:\ai-tools\queen-local3d-1229'); W = R / 'part/head'; K = Path(r'D:\ai-tools\char-turntable\skill\anime-char-sheet')
sys.path.insert(0, str(K / 'scripts')); sys.dont_write_bytecode = True
import gpt_sub
cfg = json.loads((K / 'config.json').read_text('utf-8'))['gpt']['subscription']
END = '\nSmooth glossy anime figure shading, soft even frontal lighting without strong shadows, plain flat mid-grey background (#808080), no floor, no shadow on the background, no text, square picture. Orthographic camera at eye height.\n'
J = {
 'front': (['guide_face'], 'The image is a close-up of an adult anime queen. Draw the HEAD PART of a 3D figure of the SAME woman before any hair is attached: a completely bald smooth mannequin head with a natural rounded skull, both ears fully visible, and a plain bare neck that ends in a clean flat cut. NO hair at all, no hair strands, no hairline, no crown, no buns, no pearls, no earrings, no collar, no rose, no clothes, no shoulders. '
   'Keep the FACE exactly like the image: same face width, same soft jaw and small pointed chin, same gentle half-lidded amber golden eyes with dark brown upper lashes and one white highlight, same thin light-brown eyebrows, same tiny nose, same small closed smile, same soft pink blush, same warm pale skin. Full eyebrows and outer lash tips are visible now because no hair covers them. '
   'Exactly front view, perfectly symmetrical, head upright. The skull top is near the top edge with a small margin, the neck cut near the bottom with a small margin, the whole head is inside the picture. '),
 'left': (['out_front'], 'The image is the front view of a bald anime figure head. Draw the SAME head seen from the exact SIDE, turned 90 degrees so that it faces the LEFT edge of the picture: a true profile with only one eye visible. Same height of skull top, eye, nose, mouth, chin and neck cut as in the front picture. Soft anime profile: smooth forehead, tiny upturned nose, small lips, small chin, well rounded back of the skull with natural depth, one ear in the middle, bare neck leaning slightly forward and ending in the same flat cut. Same colors, same amber eye with dark upper lashes seen from the side, thin eyebrow, soft blush. No hair, no accessories, no clothes. '),
 'back': (['out_front'], 'The image is the front view of a bald anime figure head. Draw the SAME head seen from exactly BEHIND: smooth plain bald back of the skull, both ears seen from behind at the same height and same width, bare neck with the same flat cut at the same height. Same outer silhouette, size and position as in the front picture. No face, no hair, no accessories, no clothes, no seams. '),
}
for name in sys.argv[1:]:
    refs, P = J[name.split('@')[0]]; out = W / f'out_{name}.png'
    if out.exists(): print(name, '이미 있음'); continue
    ok, say = gpt_sub.state(cfg['full_percent'])
    if not ok: print(name, say); break
    t = time.time(); print(name, gpt_sub.draw(cfg, P + END, [W / f'{r}.png' for r in refs], '1024x1024', out, R / f'log/drawh_{name}.txt'), f'{time.time() - t:.0f}초', say, flush=True)
