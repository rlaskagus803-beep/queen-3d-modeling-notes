# pasm.py 뒤에 이어서 도는 다듬기: 치마를 코트 안에 넣기, 팔과 손목, 단추, 장미, 귀걸이
for p in O.values():
    q = p['img'].replace('work/f/f', 'work/f/g_f').replace('_tex.png', '.png'); p['img'] = q if '/g_f' in q and os.path.exists(q) else p['img']
def adj(f, n): E = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; E = np.r_[E, E[:, ::-1]]; d = np.maximum(np.bincount(E[:, 0], minlength=n), 1); return lambda x: np.bincount(E[:, 0], x[E[:, 1]], n) / d
def sample(p, k=4): g = [(i / k + 1 / (3 * k), j / k + 1 / (3 * k)) for i in range(k) for j in range(k - i)]; T = p['v'][p['f']]; return np.concatenate([T[:, 0] * (1 - a - b) + T[:, 1] * a + T[:, 2] * b for a, b in g])
NT, DZ = 180, 8.; yc = lambda z: np.interp(z, [-1130, -900, -500], [0, -10, -38]); pol = lambda v: (np.arctan2(v[:, 0] - CX, -(v[:, 1] - yc(v[:, 2]))), np.hypot(v[:, 0] - CX, v[:, 1] - yc(v[:, 2])))
from scipy import ndimage as ND
def shell(p, zt, zb, how='min'):
    s = sample(p); t, r = pol(s); i = ((t + np.pi) / (2 * np.pi) * NT).astype(int) % NT; j = ((zt - s[:, 2]) / DZ).astype(int); n = int((zt - zb) / DZ) + 1; m = (j >= 0) & (j < n); R_ = np.full((n, NT), np.inf if how == 'min' else -np.inf); (np.minimum if how == 'min' else np.maximum).at(R_, (j[m], i[m]), r[m]); return R_
def inside(p, C, zt, gap, grow, it=12, top=1e9):  # 천이 겉옷 안쪽에 들도록 안으로 당긴다
    n, _ = C.shape; F = np.isfinite(C); D = np.where(F, C, 1e4)
    for a in range(NT):  # 끝단 아래로는 조금씩 풀어 준다
        k = np.where(F[:, a])[0]
        if len(k) and k[-1] < n - 1: D[k[-1] + 1:, a] = C[k[-1], a] + grow * DZ * np.arange(1, n - k[-1])
    D = ND.minimum_filter(D, (3, 3), mode=('nearest', 'wrap')); D = np.where(D < 5e3, D, np.nan); E = np.where(np.isfinite(D), D, 1e3); t, r = pol(p['v']); q = [((zt - p['v'][:, 2]) / DZ - .5).clip(0, n - 1), ((t + np.pi) / (2 * np.pi) * NT - .5)]; lim = ND.map_coordinates(np.minimum(E, 900), q, order=1, mode='grid-wrap'); lim = np.where(lim > 600, 1e3, lim); need = np.minimum(0, lim - gap - r); need[p['v'][:, 2] > top] = 0; A = adj(p['f'], len(r)); d = need.copy()
    for _ in range(it): d = np.minimum(need, .5 * d + .5 * A(d))
    k = (np.maximum(r + d, 8) / np.maximum(r, 1e-6))[:, None]; v = p['v'].copy(); c = np.c_[np.full(len(v), CX), yc(v[:, 2])]; v[:, :2] = c + (v[:, :2] - c) * k; p['v'] = v; return (need < -1).mean().round(3), d.min().round(1)
def squeeze(p, C, zt, gap, grow, lo=.35, top=1e9, bot=-1e9):  # 겹겹이 놓인 순서는 그대로 두고 통째로 오므린다
    n, _ = C.shape; F = np.isfinite(C); D = np.where(F, C, 1e4)
    for a in range(NT):
        k = np.where(F[:, a])[0]
        if len(k) and k[-1] < n - 1: D[k[-1] + 1:, a] = C[k[-1], a] + grow * DZ * np.arange(1, n - k[-1])
    W = ('nearest', 'wrap'); D = ND.minimum_filter(D, (3, 3), mode=W); M = shell(p, zt, zt - (n - 1) * DZ, 'max'); M = np.where(np.isfinite(M), M, 0); M = ND.maximum_filter(M, (3, 3), mode=W); q = np.where((D < 5e3) & (M > 1), (D - gap) / np.maximum(M, 1), 1).clip(lo, 1); q = ND.minimum_filter(q, (3, 5), mode=W); q = ND.gaussian_filter(q, (2, 2.5), mode=W); v = p['v']; t, r = pol(v); k = ND.map_coordinates(q, [((zt - v[:, 2]) / DZ - .5).clip(0, n - 1), (t + np.pi) / (2 * np.pi) * NT - .5], order=1, mode='grid-wrap'); w = ss((top - v[:, 2]) / 20) * ss((v[:, 2] - bot) / 60); k = 1 + (k - 1) * w; c = np.c_[np.full(len(v), CX), yc(v[:, 2])]; v = v.copy(); v[:, :2] = c + (v[:, :2] - c) * k[:, None]; p['v'] = v; return k.min().round(2), k.mean().round(2)
# 붉은 치마 앞쪽 안감이 주름단보다 길게 늘어진 것을 위로 올린다
v = O['Skirt']['v']; w = ss((118 - np.abs(v[:, 0] - CX)) / 25) * ss((-20 - v[:, 1]) / 20) * (v[:, 2] < -690) * (v[:, 2] > -905) * ss((v[:, 1] + 104) / 10); v[:, 2] = np.where(w > 0, v[:, 2] + (-690 + (v[:, 2] + 690) * .5 - v[:, 2]) * w, v[:, 2])
CO = shell(O['Coat'], -430, -1215); print('치마를 코트 안으로', squeeze(O['Skirt'], CO, -430, 10, 1.2)); print('상체 허리를 치마 안으로', squeeze(O['Top'], np.minimum(shell(O['Skirt'], -430, -700), shell(O['Coat'], -430, -700)), -430, 2, 0, top=-484)); print('다리를 치마 안으로', squeeze(O['Legs'], shell(O['Skirt'], -430, -760), -430, 5, 3, bot=-760))
# 맨팔: 앞뒤로 너무 두꺼운 것을 줄이고, 끝은 소매 안에. 등은 옷깃 안에
v = O['Top']['v']; sd = np.sign(v[:, 0] - CX); a = np.abs(v[:, 0] - CX); w = ss((a - 98) / 24) * ss((-262 - v[:, 2]) / 40); w2 = ss((a - 100) / 14) * ss((-322 - v[:, 2]) / 30); cx = 116 + (-318 - v[:, 2]) * (232 - 111) / 280.; k = 1 - .5 * w2 - .3 * w2 * ss((-365 - v[:, 2]) / 30); y = (v[:, 1] + 14) * (1 - .4 * w) * (1 - .3 * w2 - .3 * w2 * ss((-365 - v[:, 2]) / 30)) - 14; y = y - 8 * ss((y - 20) / 25) * ss((-272 - v[:, 2]) / 30) * ss((v[:, 2] + 420) / 40); O['Top']['v'] = np.c_[CX + sd * np.where(w2 > 0, cx + (a - cx) * k, a), y, v[:, 2]]
if os.path.exists('work/f/g_bangs.png'): O['Bangs']['img'] = O['Curls']['img'] = 'work/f/g_bangs.png'
# 머리: 앞머리 뒤쪽 끝은 뒷머리 밑으로
v = O['Bangs']['v']; w = ss((v[:, 1] - 5) / 40) * ss((v[:, 2] + 135) / 40); c = np.array([-2, 20, -140.]); O['Bangs']['v'] = c + (v - c) * (1 - .24 * w)[:, None]; v = O['Head']['v']; w = ss((v[:, 1] - 8) / 25) * ss((v[:, 2] + 170) / 40); O['Head']['v'] = c + (v - c) * (1 - .16 * w)[:, None]
v = O['Hands']['v']; f = O['Hands']['f']; k = v[f][..., 2].max(1) < -560; u, i = np.unique(f[k], return_inverse=True); O['Hands'].update(v=v[u] + np.c_[-np.sign(v[u, 0]) * 17, np.zeros(len(u)), np.full(len(u), 14.)], f=i.reshape(-1, 3), uv=O['Hands']['uv'][k], nr=O['Hands']['nr'][u])
# 장미: v4 상체에서 장미 면만 떼어 새 옷깃 앞에 놓는다
from PIL import Image
T = V4['torso']['Torso']; I = np.asarray(Image.open(S4 + 't_torso.png').convert('RGB')).astype(float); S = I.shape[0]; v, f, uv = np.asarray(T['v'], float), T['f'], np.asarray(T['uv'], float)
g = np.stack([uv @ np.array(w) if 0 else (uv * np.array(w)[None, :, None]).sum(1) for w in ((1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6))]); col = np.stack([I[((1 - c[:, 1]) * S).astype(int).clip(0, S - 1), (c[:, 0] * S).astype(int).clip(0, S - 1)] for c in g]).mean(0); fc = v[f].mean(1); red = (col[:, 0] > 62) & (col[:, 1] < .5 * col[:, 0]) & (np.hypot(fc[:, 0] + 3.5, fc[:, 2] + 262) < 31) & (fc[:, 1] < -50)
A = adj(f, len(v)); w = np.zeros(len(v)); w[f[red]] = 1; w = A(A(w)); k = red | ((w[f].mean(1) > .55) & (np.hypot(fc[:, 0] + 3.5, fc[:, 2] + 262) < 30) & (fc[:, 1] < -50)); u, i = np.unique(f[k], return_inverse=True); O['Rose'] = dict(v=v[u], f=i.reshape(-1, 3), uv=uv[k], nr=T['nr'][u], img=S4 + 't_torso.png', keys={}); print('장미', k.sum(), v[u].min(0).round(), v[u].max(0).round())
def front(p, x, z, r=5):  # 그 자리의 겉옷 앞면 깊이
    s = SM.setdefault(id(p), sample(p, 5)); m = np.hypot(s[:, 0] - x, s[:, 2] - z) < r; return s[m, 1].min() if m.any() else None
SM = {}; y = front(O['Top'], -5, -262, 12); O['Rose']['v'][:, 1] += y - 2 - np.percentile(O['Rose']['v'][:, 1], 80)
# 작은 것들(금단추, 진주, 펜던트)은 둥근 모양을 만들고 그림 한 장(sm.png)을 같이 쓴다
def ball(c, r, tile, seg=11, rings=6, sq=1., ax=(0, -1, 0)):
    a = np.linspace(0, np.pi, rings + 1)[:, None]; b = np.linspace(0, 2 * np.pi, seg, endpoint=False)[None]; w = np.array(ax, float); w /= np.linalg.norm(w); t = np.cross([0, 0, 1.], w); t /= np.linalg.norm(t); s = np.cross(w, t); N = np.stack([np.cos(a) * np.ones_like(b), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)], -1).reshape(-1, 3); D = N[:, :1] * w * sq + N[:, 1:2] * t + N[:, 2:] * s; nr = N[:, :1] * w / sq + N[:, 1:2] * t + N[:, 2:] * s; nr /= np.linalg.norm(nr, axis=1, keepdims=True); F = []
    for i in range(rings):
        for j in range(seg):
            p, q, m, n = i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + j, (i + 1) * seg + (j + 1) % seg
            if i: F.append((p, m, q))
            if i < rings - 1: F.append((q, m, n))
    F = np.array(F); V = np.array(c, float) + D * r; e = V[F]; F = F if np.einsum('ij,ij->i', np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), nr[F].mean(1)).mean() > 0 else F[:, ::-1]; uv = np.stack([nr[:, 0] * .46 + .5, nr[:, 2] * .46 + .5], 1) * [.25, 1] + [tile * .25, 0]; return V, F, uv[F], nr
def star(c, r, h, tile):  # 네 갈래 별 십자
    P_ = []; L = [1.55, .62, .85, .62]
    for i in range(8): a = np.pi / 4 * i; q = r * L[i // 2] if i % 2 == 0 else r * .2; P_.append((np.sin(a) * q, 0, -np.cos(a) * q))
    P_ += [(0, -h, 0), (0, h, 0)]; V, F = np.array(P_), []
    for i in range(8): F += [(i, (i + 1) % 8, 8), ((i + 1) % 8, i, 9)]
    F = np.array(F); e = V[F]; n = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]); o = np.einsum('ij,ij->i', n, e.mean(1)); F[o < 0] = F[o < 0][:, ::-1]; e = V[F]; n = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True); U = np.stack([n[:, 0] * .4 + .5, n[:, 2] * .4 + .5], 1)[:, None] + (e[..., [0, 2]] / r) * .06; return e.reshape(-1, 3) + np.array(c), np.arange(len(F) * 3).reshape(-1, 3), U.clip(.04, .96) * [.25, 1] + [tile * .25, 0], np.repeat(n, 3, 0)
def join(name, L): V, F, U, N_ = [], [], [], []; n = 0; [(V.append(v), F.append(f + n), U.append(u), N_.append(m), n := n + len(v)) for v, f, u, m in L]; O[name] = dict(v=np.concatenate(V), f=np.concatenate(F), uv=np.concatenate(U), nr=np.concatenate(N_), img='work/f/sm.png', keys={})
yy, xx = np.mgrid[:256, :256] / 127.5 - 1; zz = np.sqrt(np.clip(1 - xx ** 2 - yy ** 2, 0, 1)); hl = np.clip((-.42 * xx - .5 * yy + .76 * zz), 0, 1); til = []
for base, dark, spec, pw in (((226, 172, 74), (96, 52, 12), (255, 246, 205), 14), ((246, 226, 226), (178, 138, 142), (255, 255, 255), 30), ((236, 178, 62), (120, 66, 14), (255, 240, 180), 6), ((60, 60, 60), (20, 20, 20), (200, 200, 200), 20))[:3]: d = np.clip(hl, 0, 1)[..., None]; rim = (np.clip(xx * .5 + yy * .7, 0, 1) ** 3)[..., None] * .35; til.append(np.array(dark) * (1 - d ** .8) + np.array(base) * d ** .8 * 1.02 + (np.array(spec) - np.array(base)) * (hl[..., None] ** pw) + np.array(base) * rim * .5)
H = V4['head']['Head']; hv = np.asarray(H['v']); hu = np.asarray(H['uv']).reshape(-1, 2); hi = np.asarray(H['f']).ravel(); I2 = np.asarray(Image.open(S4 + 't_head.png').convert('RGB')).astype(float); S2 = I2.shape[0]; m = (hv[hi, 2] < -207) & (hv[hi, 1] < -5) & (np.abs(hv[hi, 0]) < 16); nc = np.median(I2[((1 - hu[m, 1]) * S2).astype(int).clip(0, S2 - 1), (hu[m, 0] * S2).astype(int).clip(0, S2 - 1)], 0); print('목 색', nc.round()); til.append(nc * (1.02 - .42 * np.clip((yy + 1) / 2, 0, 1) ** 1.3)[..., None])
Image.fromarray(np.hstack(til).clip(0, 255).astype('u1')).save('work/f/sm.png')
B_ = []
for ox, oz in ((378, 450), (375, 478), (351, 537), (330, 583), (453, 450), (453, 478), (464, 505), (478, 538), (491, 584), (363, 507)):  # 원화의 코트 단추 자리
    x, z = ox - 422.6, -oz; y = front(O['Coat'], x, z, 5); print('단추', ox, oz, y) if y is None else B_.append(ball((x, y - .5, z), 6.2, 0, sq=.55))
for sg in (1, -1):
    q = O['Sleeve_L' if sg > 0 else 'Sleeve_R']; s = sample(q, 5)
    for ax, az in ((655, 541), (664, 556), (672, 572)): x = (ax - 422.6 - CX) * sg + CX; m = np.hypot(s[:, 0] - x, s[:, 2] + az) < 5; y = s[m, 1].min() if m.any() else -10; B_.append(ball((x, y - .5, -az), 4.6, 0, 10, 6, .6))
join('Buttons', B_); e = O.pop('Earrings')['v']; E_ = []
for sg in (1, -1): m = (e[:, 0] * sg > 0); c = e[m].mean(0); E_ += [ball((c[0], c[1], -186.5), 5, 1, 14, 10), ball((c[0], c[1], -197), 5.6, 1, 14, 10)]
join('Earrings', E_); y = front(O['Top'], -4, -300, 8); join('Pendant', [star((-4.6, y - 4, -300), 12, 3.4, 2), ball((-4.6, y - 5.5, -300), 3, 2, 10, 6)])

# 목: 옷깃 안으로 이어지는 살. 위쪽은 머리의 목 안에 들어간다
c = np.array([0., -5.5]); rx, ry = 19., 17.; R_ = [(-213, .9, .02), (-221, .99, .2), (-232, 1.03, .45), (-246, 1.12, .75), (-264, 1.25, .97)]; a = np.linspace(0, 2 * np.pi, 25)[:-1]; V = np.concatenate([np.c_[c[0] + np.sin(a) * rx * k, c[1] - np.cos(a) * ry * k + (i > 1) * 1.5 * (i - 1), np.full(24, z)] for i, (z, k, t) in enumerate(R_)]); F, U = [], []
for i in range(4):
    for j in range(24):
        p, q, m_, n_ = i * 24 + j, i * 24 + (j + 1) % 24, (i + 1) * 24 + j, (i + 1) * 24 + (j + 1) % 24; t0, t1 = 1 - R_[i][2], 1 - R_[i + 1][2]; F += [(p, m_, q), (q, m_, n_)]; U += [((.875, t0), (.875, t1), (.876, t0)), ((.876, t0), (.875, t1), (.876, t1))]
F = np.array(F); N_ = np.tile(np.c_[np.sin(a), -np.cos(a), np.zeros(24)], (5, 1)); e = V[F]; F, U = (F, np.array(U)) if np.einsum('ij,ij->i', np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), N_[F].mean(1)).mean() > 0 else (F[:, ::-1], np.array(U)[:, ::-1]); O['Neck'] = dict(v=V, f=F, uv=U, nr=N_, img='work/f/sm.png', keys={})
# 뒤통수로 비치는 앞머리 끝과 머리통을 앞으로 당긴다(뒷머리에 가려지는 곳)
v = O['Bangs']['v']; m = (v[:, 1] > 22) & (v[:, 2] < -95); v[m, 1] = 22 + (v[m, 1] - 22) * .35; v = O['Head']['v']; m = (v[:, 1] > 12) & (v[:, 2] < -95); v[m, 1] = 12 + (v[m, 1] - 12) * .6
# 턱: 원화에서 잰 턱선 반폭에 맞춰 아래턱을 넓히고 끝을 둥글린다(12-29 "턱도 완전 트릴이네"). 입 높이부터 턱 끝까지 서서히
JZ = np.array([-176, -180, -184, -187, -190, -193, -196, -199, -202, -205, -207.5, -209.5, -211, -212.5]); G_ = np.array([1, 1.01, 1.03, 1.055, 1.09, 1.14, 1.2, 1.28, 1.38, 1.51, 1.66, 1.76, 1.76, 1.5])
s = sample(dict(v=O['Head']['v'], f=np.asarray(O['Head']['f'])), 8); s = s[s[:, 1] < -18]; RG = []
for z in JZ: q = s[np.abs(s[:, 2] - z) < .7]; i = np.argmax(np.abs(q[:, 0]) - .8 * q[:, 1]); RG.append(abs(q[i, 0]))
RG = np.maximum(RG, 1.5); print('턱 반폭', [(int(-z), round(r, 1), round(r * g, 1)) for z, r, g in zip(JZ, RG, G_)])
def jaw(v):
    x, y, z = v.T; g = np.interp(-z, -JZ, G_); g = np.where(-z > 212.5, G_[-1] + (1 - G_[-1]) * ss((-z - 212.5) / 5), g); r = np.interp(-z, -JZ, RG); w = ss((-22 - y) / 22); a = np.abs(x); return np.c_[np.sign(x) * (a + (g - 1) * np.minimum(a, r) * w), y, z]
for k in ('Head', 'Face_Lip_low', 'Face_Lip_top', 'Face_Tongue'):
    if k in O:
        v0 = O[k]['v']; v1 = jaw(v0); O[k]['keys'] = {q: jaw(v0 + d) - v1 for q, d in O[k]['keys'].items()}; O[k]['v'] = v1
# 넓힌 자리의 톱니를 편다. 입술 둘레는 안 건드린다
v = O['Head']['v'].copy(); f = np.asarray(O['Head']['f']); A1 = adj(f, len(v)); A = lambda q: np.stack([A1(q[:, i]) for i in range(3)], 1); x, y, z = v.T; e_ = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); u_, c_ = np.unique(e_, axis=0, return_counts=True); bd = np.zeros(len(v), bool); bd[u_[c_ == 1].ravel()] = 1
w = ss((-176 - z) / 8) * ss((-14 - y) / 12) * (1 - ss((26 - np.abs(x)) / 5) * ss((z + 200) / 5)) * ~bd
for _ in range(14): v += (.55 * w)[:, None] * (A(v) - v); v -= (.5 * w)[:, None] * (A(v) - v)
print('턱 펴기 최대 이동', np.abs(v - O['Head']['v']).max().round(2)); O['Head']['v'] = v
H_ = O['Head']; f = np.asarray(H_['f']); e = H_['v'][f]; m = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]); N_ = np.stack([np.bincount(f.ravel(), np.repeat(m[:, i], 3), len(H_['v'])) for i in range(3)], 1); N_ /= np.maximum(np.linalg.norm(N_, axis=1, keepdims=True), 1e-9); H_['nr'] = N_ if H_.get('nr') is not None else None
# 턱 밑과 목은 그늘지게 해서 얼굴선이 목과 섞이지 않게 한다
I = np.asarray(Image.open(S4 + 't_head.png').convert('RGB')).astype('f4').copy(); S = I.shape[0]; v = O['Head']['v']; f = np.asarray(O['Head']['f']); uv = np.asarray(O['Head']['uv']); W_ = np.zeros((S, S), 'f4'); rz = np.interp(-v[:, 2], -JZ, RG * G_); dn = N_[:, 2]; wv = ss((-dn - .25) / .4) * ss((-178 - v[:, 2]) / 12) * ss((v[:, 1] + 58) / 10); wv = np.maximum(wv, ss((-203 - v[:, 2]) / 6) * ss((v[:, 1] + 42) / 8)); A = adj(f, len(v))
for _ in range(16): wv = .4 * wv + .6 * A(wv)
for t in np.where(wv[f].max(1) > .01)[0]:
    P_ = np.c_[uv[t][:, 0] * S - .5, (1 - uv[t][:, 1]) * S - .5]; lo, hi = np.floor(P_.min(0) - 1).astype(int).clip(0, S - 1), np.ceil(P_.max(0) + 1).astype(int).clip(0, S - 1); X, Y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)); a, b, c = P_; D = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(D) < 1e-6: continue
    l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / D; l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / D; l3 = 1 - l1 - l2; m = np.minimum(np.minimum(l1, l2), l3) > -.6; q = (np.stack([l1, l2, l3], -1).clip(0, 1) * wv[f[t]]).sum(-1).clip(0, 1); W_[Y[m], X[m]] = np.maximum(W_[Y[m], X[m]], q[m])
W_ = ND.gaussian_filter(W_, 5)[..., None] * .7; sh = np.array([186, 118, 112], 'f4'); l = (I @ np.array([.3, .55, .15], 'f4'))[..., None]; I = I * (1 - W_) + W_ * sh * (.75 + .25 * l / 170); Image.fromarray(I.clip(0, 255).astype('u1')).save('work/f/g_head.png', compress_level=3); O['Head']['img'] = 'work/f/g_head.png'
