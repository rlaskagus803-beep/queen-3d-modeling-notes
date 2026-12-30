"""파츠판 v4: v3 위에 올림머리(도톰한 결 덩이, 땋은 줄, 진주 줄)를 직접 만들어 바꾸고, 정수리 결을 곡선으로 고친다. asm_v3.pkl → asm.pkl"""
import pickle, sys, re, numpy as np; from PIL import Image; from scipy import ndimage as ND
O = pickle.load(open('work/f/asm_v3b.pkl', 'rb')); ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1)); rng = np.random.default_rng(11); lum = lambda c: c @ np.array([.3, .55, .15])
src = open('scripts/pasm2.py', encoding='utf-8').read(); i = src.index('def ball('); exec(src[i:src.index('def star(')])  # 진주 만드는 함수
def normals(v, f): e = v[f]; m = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]); N = np.stack([np.bincount(f.ravel(), np.repeat(m[:, i], 3), len(v)) for i in range(3)], 1); return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
ART = np.asarray(Image.open('ref/queen_original.png').convert('RGB')).astype('f8')
def ramp_of(c): c = c[np.argsort(lum(c))]; k = len(c); return np.stack([c[int(t * k):int(t * k) + k // 24 + 1].mean(0) for t in np.linspace(.03, .97, 24)])
q = np.concatenate([ART[84:188, 494:548].reshape(-1, 3), ART[84:188, 296:352].reshape(-1, 3)]); q = q[(lum(q) > 88) & (q[:, 0] - q[:, 2] > 26)]; RB_ = ramp_of(q); _r = np.load('work/f/ramps.npz'); RB_ = RB_ * .45 + _r['fr'] * .2 + _r['bk'] * .35; print('올림머리 색', RB_[[0, 8, 16, 23]].round())
T_ = rng.standard_normal((40, 512)); nz = lambda s, x: (lambda t: (lambda j, f: T_[s % 40, j % 512] * (1 - f) + T_[s % 40, (j + 1) % 512] * f)(np.floor(t).astype(int), (t - np.floor(t)) ** 2 * (3 - 2 * (t - np.floor(t)))))(x + 200.)
# 원화에서 잰 자리: 진주 줄 X=80쯤, 바깥 끝 127, 위 -79, 아래 -191
X0, AX, YC, AY, ZC, AZ = 79., 48., 34., 44., -135.5, 55.; W = np.array([.8, .85, .95, 1.1, 1.2, 1.15, 1., .85, .8]); W = W / W.sum() * 214; TB = np.r_[0, np.cumsum(W)] - 107; NL = len(W); GR = np.array([.94, .98, 1.02, .99, 1.05, 1.0, 1.03, .98, .94])
def lobe(i, u, ps):  # i번째 덩이, u=-1..1 가로, ps=0..1 앞에서 뒤로
    s = np.sin(np.pi * ps); th = np.radians((TB[i] + TB[i + 1]) / 2 + u * (TB[i + 1] - TB[i]) / 2 + 9 * np.sin(np.pi * (ps - .5)) * s); pf = np.sqrt(np.clip(1 - (.985 * u) ** 2, 0, 1)); g = GR[i] * (1 - .33 * (1 - pf) * (.3 + .7 * s))
    k = .64; x = X0 + np.cos(th) * AX * np.maximum(s, 0) ** .8 * g + 3.5 * pf * (1 - s); y = YC - np.cos(np.pi * ps) * (AY * (.93 + .07 * pf)) * (1 - .10 * np.sin(th) ** 2); z = ZC + np.sin(th) * AZ * (k + (1 - k) * s ** .8) * g; return np.stack([x, y, z], -1)
NU, NP = 8, 18; uu = np.sin(np.linspace(-1, 1, NU + 1) * np.pi / 2) * .5 + np.linspace(-1, 1, NU + 1) * .5; pp = (1 - np.cos(np.linspace(0, 1, NP + 1) * np.pi)) / 2 * .55 + np.linspace(0, 1, NP + 1) * .45
V, F, U = [], [], []; n = 0; HB = .86  # 그림 아래쪽 86%는 덩이, 나머지는 땋은 줄
for i in range(NL):
    a, b = np.meshgrid(uu, pp); v = lobe(i, a, b).reshape(-1, 3); uv = np.c_[(i + .5 + a.ravel() * .46) / NL, b.ravel() * (HB - .01) + .005]; idx = np.arange(len(v)).reshape(NP + 1, NU + 1); A, B_, C, D = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(); f = np.r_[np.c_[A, B_, C], np.c_[B_, D, C]]; V.append(v); F.append(f + n); U.append(uv[f]); n += len(v)
nL = n
# 땋은 줄: 진주 안쪽에 두 줄. 비스듬한 도톰한 알을 번갈아 겹친다
ring = lambda t, sy, sz: np.stack([0 * t, -np.cos(t) * sy, np.sin(t) * sz], -1); BA, BR = 8, 5
for r_, (bx, sy, sz, num, sgn) in enumerate(((72.5, 37., 45., 19, 1), (66.5, 35., 43., 18, -1))):
    for j in range(num):
        t = (j + .5 * r_) / num * 2 * np.pi; c = np.array([bx, YC, ZC]) + ring(np.array(t), sy, sz); d = ring(np.array(t + .01), sy, sz) - ring(np.array(t - .01), sy, sz); d /= np.linalg.norm(d); ex = np.array([1., 0, 0]); e = d * .78 + ex * .62 * sgn; e /= np.linalg.norm(e); o_ = np.cross(d, ex); o_ /= np.linalg.norm(o_); w = np.cross(e, o_); al = np.linspace(0, np.pi, BR + 1); be = np.linspace(0, 2 * np.pi, BA, endpoint=False); A, B_ = np.meshgrid(al, be, indexing='ij'); v = c + (np.cos(A)[..., None] * e * 10.5 + np.sin(A)[..., None] * (np.cos(B_)[..., None] * w * 5.2 + np.sin(B_)[..., None] * o_ * 5.6)); v = v.reshape(-1, 3)
        f, uv = [], []
        for p in range(BR):
            for s in range(BA):
                a, b, c_, d_ = p * BA + s, p * BA + (s + 1) % BA, (p + 1) * BA + s, (p + 1) * BA + (s + 1) % BA; ua = lambda s, p: ((r_ * .5 + ((j % 6) + (s / BA) * .94 + .03) / 12), HB + .012 + (p / BR) * (1 - HB - .024))
                if p: f.append((a, c_, b)); uv.append((ua(s, p), ua(s, p + 1), ua(s + 1, p)))
                if p < BR - 1: f.append((b, c_, d_)); uv.append((ua(s + 1, p), ua(s, p + 1), ua(s + 1, p + 1)))
        V.append(v); F.append(np.array(f) + n); U.append(np.array(uv)); n += len(v)
# 안쪽 받침(머리와 이어지는 속)
t = np.linspace(0, 2 * np.pi, 20, endpoint=False); R_ = [(80, .93), (70, .97), (60, .9), (52, .55)]; v = np.concatenate([np.array([x, YC, ZC]) + ring(t, 36 * k, 45 * k) for x, k in R_]); f = []; uv = []
for p in range(3):
    for s in range(20): a, b, c_, d_ = p * 20 + s, p * 20 + (s + 1) % 20, (p + 1) * 20 + s, (p + 1) * 20 + (s + 1) % 20; f += [(a, c_, b), (b, c_, d_)]; q0 = lambda s, p: (.5 / NL + .008 * (s % 4 - 2), .02 + .02 * p); uv += [(q0(s, p), q0(s, p + 1), q0(s + 1, p)), (q0(s + 1, p), q0(s, p + 1), q0(s + 1, p + 1))]
V.append(v); F.append(np.array(f) + n); U.append(np.array(uv)); V, F, U = np.concatenate(V), np.concatenate(F), np.concatenate(U)
def orient(V, F, C): e = V[F]; o = np.einsum('ij,ij->i', np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), e.mean(1) - C); return o
o = orient(V, F, np.array([X0 - 15, YC, ZC])); m = np.arange(len(F)) < NL * NU * NP * 2
if (o[m] > 0).mean() < .5: F[m] = F[m][:, ::-1]; U[m] = U[m][:, ::-1]
N_ = normals(V, F)
# 그림: 덩이마다 결과 그늘과 빛
S = 1024; I = np.zeros((S, S, 3)); L = np.array([-.25, -.62, .74]); H_ = int(S * HB); bb = (np.arange(H_) + .5 - .005 * S) / (S * (HB - .01)); 
for i in range(NL):
    x0, x1 = round(i * S / NL), round((i + 1) * S / NL); a = ((np.arange(x0, x1) + .5) / S * NL - i - .5) / .46; A, B_ = np.meshgrid(a.clip(-1, 1), bb.clip(0, 1)); h = 1e-3; p = lobe(i, A, B_); du = lobe(i, (A + h).clip(-1, 1), B_) - lobe(i, (A - h).clip(-1, 1), B_); dp = lobe(i, A, (B_ + h).clip(0, 1)) - lobe(i, A, (B_ - h).clip(0, 1)); nn = np.cross(du, dp); nn /= np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-9; nn *= np.sign((nn * (p - np.array([X0 - 15, YC, ZC]))).sum(-1, keepdims=True)); lf = nn @ L
    w = A + .10 * np.sin(B_ * 5 + i); v = .63 + .34 * lf + .07 * nz(i, w * 2.6) + .065 * nz(i + 11, w * 6) + .035 * nz(i + 22, w * 14) + .015 * nz(i + 5, w * 30); v -= .52 * ss((np.abs(A) - .72) / .28) ** 1.3 + .22 * (1 - ss(np.minimum(B_, 1 - B_) / .13)); v += .36 * np.exp(-((B_ - .27 - .025 * nz(i + 3, w * 5)) / .07) ** 2) * (1 - A ** 2).clip(0) +   .26 * np.exp(-((B_ - .62 - .02 * nz(i + 8, w * 5)) / .09) ** 2) * (1 - A ** 2).clip(0); v = v.clip(0, 1) * 23; I[:H_, x0:x1] = np.stack([np.interp(v, np.arange(24), RB_[:, c]) for c in range(3)], -1)
g = np.arange(S); yb = (g[H_:] - H_) / (S - H_)
for k in range(12):
    x0, x1 = round(k * S / 12), round((k + 1) * S / 12); a = (np.arange(x0, x1) - x0) / (x1 - x0); A, B_ = np.meshgrid(a, yb); w = np.sin(2 * np.pi * (A - .25)) ; v = .56 + .15 * np.cos(2 * np.pi * (A - .25)) + .08 * nz(k + 7, A * 9) + .06 * nz(k + 19, A * 21) - .45 * (1 - ss(np.minimum(B_, 1 - B_) / .30)) + .16 * np.exp(-((B_ - .45) / .1) ** 2) * (np.cos(2 * np.pi * (A - .25)) > 0); v = v.clip(0, 1) * 23; I[H_:, x0:x1] = np.stack([np.interp(v, np.arange(24), RB_[:, c]) for c in range(3)], -1)
Image.fromarray(I[::-1].clip(0, 255).astype('u1')).save('work/f/g_bun4.png'); Image.fromarray(I[::-1].clip(0, 255).astype('u1')).save('work/p/_bun.png')
yy, xx = np.mgrid[:256, :256] / 127.5 - 1; zz = np.sqrt(np.clip(1 - xx ** 2 - yy ** 2, 0, 1)); hl = np.clip(-.45 * xx - .52 * yy + .72 * zz, 0, 1)[..., None]; rm = np.clip(np.hypot(xx, yy), 0, 1)[..., None]; pc = np.array([206, 164, 160.]) * (1 - hl ** .7) + np.array([252, 238, 232.]) * hl ** .7; pc = pc * (1 - .18 * rm ** 6) + np.array([255, 214, 206.]) * .16 * (np.clip(xx * .5 + yy * .75, 0, 1)[..., None] ** 2); pc += (255 - pc) * np.clip((hl - .955) / .03, 0, 1); sm = np.asarray(Image.open('work/f/sm.png').convert('RGB')).astype('f8').copy(); sm[:, 256:512] = pc; Image.fromarray(sm.clip(0, 255).astype('u1')).save('work/f/sm4.png')
for k in [k for k in O if O[k]['img'] == 'work/f/sm.png']: O[k]['img'] = 'work/f/sm4.png'
# 진주: 앞 줄이 원화처럼 살짝 바깥으로 휘게
P_ = []; NPR = 21
for j in range(NPR): t = j / NPR * 2 * np.pi; c = np.array([X0 - 1 + 6 * np.cos(np.sin(t) * 1.3) - 3, YC, ZC]) + ring(np.array(t), 46.5, 48.); d = c - np.array([X0 - 22, YC, ZC]); P_.append(ball(c, 6.7, 1, 12, 6, 1., d))
for dx, dy, dz, r in ((-10, -34, 38, 5.6), (-14, -22, 46, 5.2)): c = np.array([X0 + dx, YC + dy, ZC + dz]); P_.append(ball(c, r, 1, 10, 6, 1., (.2, -1, .3)))
pv = np.concatenate([p[0] for p in P_]); pu = np.concatenate([p[2] for p in P_]); pn = np.concatenate([p[3] for p in P_]); k = 0; pf = []
for p in P_: pf.append(p[1] + k); k += len(p[0])
pf = np.concatenate(pf); mir = lambda v: np.c_[-v[:, 0] - 4., v[:, 1:]]; mn = lambda v: v * [-1, 1, 1]
for sg, nm in ((1, 'Bun_L'), (-1, 'Bun_R')): O[nm] = dict(v=V if sg > 0 else mir(V), f=F if sg > 0 else F[:, ::-1], uv=U if sg > 0 else U[:, ::-1], nr=N_ if sg > 0 else mn(N_), img='work/f/g_bun4.png', keys={})
O['Pearls'] = dict(v=np.r_[pv, mir(pv)], f=np.r_[pf, pf[:, ::-1] + len(pv)], uv=np.r_[pu, pu[:, ::-1]], nr=np.r_[pn, mn(pn)], img='work/f/sm4.png', keys={})
for x in ('pasm4t.py', 'pasm4c.py', 'pasm4s.py'):
    try: q = open('scripts/' + x, encoding='utf-8').read()
    except FileNotFoundError: continue
    exec(q)
pickle.dump(O, open('work/f/asm.pkl', 'wb')); print('면', sum(len(p['f']) for p in O.values()), len(F), len(pf))
