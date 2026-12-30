"""구운 파츠를 원화 자리에 맞춰 끼운다. 단위는 원화 픽셀: X = 원화x - 422.6, Z = -원화y, Y = 깊이(앞이 -). 결과 work/f/asm.pkl
이름마다 v, f, uv, nr, img, keys. v4에서 가져오는 것: 얼굴, 눈코입, 앞머리, 앞 컬, 왕관, 귀걸이, 장갑 손, 장미."""
import sys, os, pickle, numpy as np; from scipy.interpolate import PchipInterpolator as PC; from scipy.spatial import cKDTree
SK = os.environ.get('SKIRT', 'fskirt_7'); O = {}; S4 = 'work/v3/save_v4/'; ss = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1)); V4 = {k: pickle.load(open(S4 + f'{k}.pkl', 'rb')) for k in ('head', 'face', 'hair', 'torso', 'body', 'extra')}; CX = -8.
def P(xs, ys):  # 양 끝은 곧게 이어지는 부드러운 꺾은선
    i = np.argsort(xs); xs, ys = np.array(xs, float)[i], np.array(ys, float)[i]; g = PC(xs, ys); a, b = (ys[1] - ys[0]) / (xs[1] - xs[0]), (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]); return lambda t: np.where(t < xs[0], ys[0] + a * (t - xs[0]), np.where(t > xs[-1], ys[-1] + b * (t - xs[-1]), g(np.clip(t, xs[0], xs[-1]))))
def put(name, n, M, mir=False, two=None):
    L = np.load(f'work/f/{n}_fin.npz'); v, nr = L['v'].astype(float), L['nr'].astype(float); a = np.where(np.abs(nr[:, 2:]) < .8, [[0, 0, 1.]], [[1., 0, 0]]); t1 = np.cross(a, nr); t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(nr, t1); q = M(v); m = np.cross(M(v + t1 * 1.5) - q, M(v + t2 * 1.5) - q); m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9); O[name] = dict(v=q, f=L['f'], uv=L['uv'], nr=m, img=f'work/f/{n}_tex.png', keys={})
    if mir: O[mir] = mirror(O[name])
def mirror(p, c=CX): return dict(v=np.c_[2 * c - p['v'][:, 0], p['v'][:, 1:]], f=p['f'][:, ::-1], uv=p['uv'][:, ::-1], nr=p['nr'] * [-1, 1, 1], img=p['img'], keys={})
# 상체: 가슴 폭과 높이는 원화 그대로(0.359배), 허리만 원화 높이로
zt = P([470, 80, -156, -317, -481], [-213, -353, -439, -486, -535]); wt = P([470, 330, 80, -100, -317, -481], [.93, 1, 1, 1, .93, .9])
def M_top(p): k = .359 * wt(p[:, 2]); return np.c_[p[:, 0] * k + CX, p[:, 1] * k - 38 + 0 * k, zt(p[:, 2])]
put('Top', os.environ.get('TOP', 'ftop_11s'), M_top)
# 코트: 앞섶 금테가 원화의 자리를 지나게
zc = P([499, 420, 0, -387, -466], [-430, -485, -792, -1084, -1131]); xe = P([420, 200, -150, -430], [31, 60, 113, 187]); re = P([420, 322, 213, 104, -5, -114, -222, -331, -430], [40, 52, 80, 108, 130, 152, 172, 188, 190]); xo = P([420, 200, -200, -430], [79, 168, 268, 322]); ro = P([480, 431, 403, 325, 248, 171, 94, 16, -61, -138, -215, -292, -370, -430], [113, 103, 124, 186, 216, 258, 288, 310, 333, 363, 391, 420, 449, 452])
def M_coat(p):
    x, y, z = p.T; a = np.abs(x); e, r, E, R = re(z), ro(z), xe(z), xo(z); fr = np.where(a < e, a * E / e, E + (a - e) * (R - E) / (r - e)); fr = np.where(a > r, R + (a - r) * .7, fr); w = ss((-40 - y) / 90); X = np.sign(x) * (fr * w + (1 - w) * a * R / r); ky = P([499, 420, 250, -470], [.78, .78, .74, .715])(z); return np.c_[X + CX, (y + 70) * ky - 38, zc(z)]
put('Coat', os.environ.get('COAT', 'fcoat_11s'), M_coat)
# 붉은 치마
zs = P([487, 440, 25, -300, -504], [-478, -508, -805, -1045, -1192]); xs = P([487, 420, 200, -200, -400, -504], [.70, .70, .69, .70, .745, .745]); ys_ = P([487, 420, 200, -504], [.68, .66, .6, .6])
def M_skirt(p): return np.c_[p[:, 0] * xs(p[:, 2]) + CX, (p[:, 1] + 180) * ys_(p[:, 2]) - 40, zs(p[:, 2])]
put('Skirt', SK, M_skirt)
# 다리와 장화
zl = P([500, 130, -205, -500], [-500, -690, -862, -1000]); L = np.load('work/f/flegs_11s_fin.npz')['v']; zz = L[:, 2]; hi_, lo_ = zz.max(), zz.min(); sc = 1000 / (hi_ - lo_); leg = np.median(np.abs(L[np.abs(zz - (lo_ + (hi_ - lo_) * .3)) < 20][:, 0])); print('다리 가운데', leg, '위아래', lo_, hi_, 'y', L[:, 1].min(), L[:, 1].max())
def M_leg(p): h = (p[:, 2] - (hi_ + lo_) / 2) * sc; k = P([500, 250, -500], [.44, .455, .465])(h); return np.c_[p[:, 0] * k + CX, p[:, 1] * k - 46, zl(h)]
put('Legs', 'flegs_11s', M_leg)
B = np.load('work/f/fboot_11s_fin.npz')['v']; bl, bh = B.min(0), B.max(0); m = B[:, 2] > bh[2] - 250; bc = np.array([(B[m, 0].min() + B[m, 0].max()) / 2, (B[m & (np.abs(B[:, 0]) < 60), 1].min() * .35 + B[m, 1].max() * .65)]); bs = 270 / (bh[2] - bl[2]); print('장화', bl.round(), bh.round(), bc.round())
def M_boot(p): return np.c_[(p[:, 0] - bc[0]) * bs * 1.1 + 47 + CX, (p[:, 1] - bc[1]) * bs - 34, (p[:, 2] - bl[2]) * bs - 1215]
put('Boot_L', 'fboot_11s', M_boot, 'Boot_R')
# 소매: 겨드랑이에서 소맷부리로 가는 축을 원화 팔에 맞춘다
a0, a1 = np.array([-150., 10., 470.]), np.array([108., 5., -490.]); b0, b1 = np.array([111., -18., -318.]), np.array([232., 2., -598.]); ax, bx = (a1 - a0) / np.linalg.norm(a1 - a0), (b1 - b0) / np.linalg.norm(b1 - b0); yv = np.array([0, 1., 0]); fa = np.cross(yv, ax); fa /= np.linalg.norm(fa); ga = np.cross(ax, fa); fb = np.cross(yv, bx); fb /= np.linalg.norm(fb); gb = np.cross(bx, fb); La, Lb = np.linalg.norm(a1 - a0), np.linalg.norm(b1 - b0)
def M_sleeve(p): q = p - a0; t = q @ ax; k = P([0, .3 * La, La], [.33, .32, .31])(t)[:, None]; return b0 + np.outer(t * Lb / La, bx) + np.outer(q @ fa, fb) * k + np.outer(q @ ga, gb) * k + [CX, 0, 0]
put('Sleeve_L', 'fsleeve_11', M_sleeve, 'Sleeve_R')
# 옷깃
zp = P([266, 152, 51, -255], [-300, -320, -365, -497])
def M_lapel(p): x, y, z = p.T; a = np.abs(x); w = ss((20 - y) / 140); X = np.sign(x) * (w * (a * .335 + 48 * ss(a / 110)) + (1 - w) * a * .41); return np.c_[X + CX, y * .313 - 8, zp(z)]
put('Lapel', 'flapel_11', M_lapel)
# 머리
zh = P([486, 171, -409, -501], [-42, -214, -533, -586])
kh = P([486, 300, 200, 60, -400], [.6, .56, .57, .66, .66])
def M_hair(p): return np.c_[p[:, 0] * kh(p[:, 2]) - 2, p[:, 1] * .6 + 76, zh(p[:, 2])]
put('HairBack', 'fhair_11', M_hair); b = np.load('work/f/fbun_11s_fin.npz')['v']; l, h = b.min(0), b.max(0); k = 114 / (h[2] - l[2]); print('올림머리', l.round(), h.round())
def M_bun(p): return np.c_[(p[:, 0] - l[0]) * k * .8 + 63, (p[:, 1] - (l[1] + h[1]) / 2) * k + 36, (p[:, 2] - h[2]) * k - 74]
put('Bun_L', 'fbun_11s', M_bun); O['Bun_R'] = mirror(O['Bun_L'], -2.)
# v4에서 그대로
def take(a, k, nm=None): p = V4[a][k]; O[nm or k] = dict(v=np.asarray(p['v'], float) - ([0, .5, 0] if 'Crease' in k else [0, 0, 0]), f=p['f'], uv=p['uv'], nr=p.get('nr'), img=S4 + f't_{a}.png', keys={x: np.asarray(d) for x, d in p['keys'].items()})
take('head', 'Head'); [take('face', k) for k in V4['face']]; take('hair', 'hairA', 'Bangs'); take('hair', 'Curls'); take('extra', 'Crown'); take('extra', 'Earrings'); take('body', 'Hands')
if os.path.exists('scripts/pasm2.py'): exec(open('scripts/pasm2.py', encoding='utf-8').read())
n = {k: len(p['f']) for k, p in O.items()}; print('면', sum(n.values()), {k: x for k, x in n.items() if 'Face_' not in k}); pickle.dump(O, open('work/f/asm.pkl', 'wb'))
