"""파츠 하나에 그림을 입힌다: 원화 세 장(앞, 옆, 뒤)을 겉면에 비추고, 안 보이는 곳은 뽑은 색을 원화 색감으로 바꿔 채운다.
인자: 이름 입력이름 그림크기 [방향 flbr] [--flat r,g,b,문턱]   입력 work/f/이름_{dense,low}.npz  결과 work/f/이름_tex.png, 이름_fin.npz(v,f,uv,nr)"""
import sys, json, os, time, numpy as np; sys.path.insert(0, 'scripts'); sys.dont_write_bytecode = True
from PIL import Image; from scipy import ndimage as N; from scipy.spatial import cKDTree; from camfit import fit, project; from flow import flow
np.seterr(all='ignore'); name, inp, SZ = sys.argv[1], sys.argv[2], int(sys.argv[3]); VW = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4][0] != '-' else 'flbr'; t0 = time.time(); FOV = 20.; W_ = 8
D = np.load(f'work/f/{name}_dense.npz'); v, hf, c, n = D['v'].astype('f8'), D['f'], D['c'].astype('f8'), D['n'].astype('f8'); L = np.load(f'work/f/{name}_low.npz'); lv, lf, uv = L['v'].astype('f8'), L['f'], L['uv'].astype('f8'); m1 = v / 1000.
ROT = dict(f=lambda x: x, l=lambda x: np.c_[x[:, 1], -x[:, 0], x[:, 2]], b=lambda x: np.c_[-x[:, 0], -x[:, 1], x[:, 2]], r=lambda x: np.c_[-x[:, 1], x[:, 0], x[:, 2]]); FN = dict(f='front', l='left', b='back', r='left'); GAIN = dict(f=1.5, l=.8, b=1.3, r=.8); ss = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1)); gm = lambda x: np.clip(x, 0, 1) ** (1 / 2.2)
E = np.r_[hf[:, [0, 1]], hf[:, [1, 2]], hf[:, [2, 0]]]; nv = len(v); dg = np.maximum(np.bincount(E.ravel(), minlength=nv), 1).astype(float)
def avg(x): y = x.reshape(nv, -1); r = np.stack([np.bincount(E[:, 0], y[E[:, 1], i], nv) + np.bincount(E[:, 1], y[E[:, 0], i], nv) for i in range(y.shape[1])], 1) / dg[:, None]; return r.reshape(x.shape)
def sm(x, k):
    for _ in range(k): x = .5 * x + .5 * avg(x)
    return x
ns = sm(n, 6); ns /= np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-9); own = gm(c)
cf = f'work/f/{name}_cam.json'; cams = json.load(open(cf)) if os.path.exists(cf) else {}; ff = f'work/f/{name}_flow.npz'; FL = dict(np.load(ff)) if os.path.exists(ff) else {}; VS = {}; dbg = []
for k in VW:
    p = f'work/in_{inp}_{FN[k]}.png'; I = Image.open(p).convert('RGB'); H = Image.open(p.replace('in_', 'hi_')).convert('RGB')
    if k == 'r': I, H = I.transpose(Image.FLIP_LEFT_RIGHT), H.transpose(Image.FLIP_LEFT_RIGHT); I.save(f'work/f/_{name}_r.png'); p = f'work/f/_{name}_r.png'
    if k not in cams: q, io = fit(ROT[k](m1), p, FOV); cams[k] = [float(x) for x in q]; print(k, '겹침', round(float(io), 4), [round(float(x), 2) for x in q], round(time.time() - t0, 1), flush=True)
    A = np.asarray(I).astype('f4') / 255; M = N.binary_erosion(A.max(2) > .03, iterations=2); B = np.asarray(H).astype('f4') / 255; M2 = N.binary_erosion(B.max(2) > .03, iterations=6); i = N.distance_transform_edt(~M2, return_distances=False, return_indices=True); B = np.moveaxis(B[i[0], i[1]], -1, 0)
    X, Q = ROT[k](m1), ROT[k](n); u, w = project(X, cams[k], FOV); d = X - [0, -cams[k][0], 0]; r = np.linalg.norm(d, axis=1); fc = (Q * d).sum(1) < 0
    if k not in FL:
        X2 = np.concatenate([X, X[hf].mean(1)]); Q2 = np.concatenate([Q, Q[hf].mean(1)]); c2 = np.concatenate([own, own[hf].mean(1)]); u2, w2 = project(X2, cams[k], FOV); d2 = X2 - [0, -cams[k][0], 0]; r2 = np.linalg.norm(d2, axis=1); g = (Q2 * d2).sum(1) < 0; FL[k], (a_, j_) = flow(u2[g], w2[g], r2[g], c2[g], A * N.binary_dilation(M, iterations=2)[..., None]); FL[k] = FL[k].astype('f4'); print(k, '당긴 양(1024 틀 픽셀) 평균', np.hypot(*FL[k])[M[::2, ::2]].mean().round(1), '최대', np.hypot(*FL[k])[M[::2, ::2]].max().round(1), round(time.time() - t0, 1), flush=True)
        yy, xx = np.mgrid[:512, :512]; jw = np.stack([N.map_coordinates(j_[..., i], [yy + FL[k][0] / 2, xx + FL[k][1] / 2], order=1) for i in range(3)], -1); dbg.append(np.vstack([a_, jw, (a_ + jw) / 2]))
    VS[k] = (A, M, B, u, w, r, d)
json.dump(cams, open(cf, 'w')); np.savez(ff, **FL)
if dbg: Image.fromarray((np.hstack(dbg).clip(0, 1) * 255).astype('u1')).save(f'work/f/{name}_flow.png')
def warp(k, u, w): q = [w / 2, u / 2]; return u + N.map_coordinates(FL[k][1], q, order=1, mode='nearest'), w + N.map_coordinates(FL[k][0], q, order=1, mode='nearest')
def samp(k, u, w): B = VS[k][2]; return np.stack([N.map_coordinates(B[j], [w * 2 + .5, u * 2 + .5], order=1, mode='nearest') for j in range(3)], 1)
SS, TT = {}, {}; FMIN = float(sys.argv[sys.argv.index('--face') + 1]) if '--face' in sys.argv else .14
for k, (A, M, B, u, w, r, d) in VS.items():
    face = -(ROT[k](ns) * d).sum(1) / r; G = 800; fcx = np.concatenate([np.arange(nv)]); a, b = (w * G / 1024).astype(int).clip(0, G - 1), (u * G / 1024).astype(int).clip(0, G - 1); z = np.full((G, G), 9e9); np.minimum.at(z, (a, b), r); zb = N.minimum_filter(z, 5); zc = N.minimum_filter(z, 11); tol = .006 + .003 * np.clip(np.sqrt(np.maximum(1 - face ** 2, 0)) / np.maximum(face, .15), 0, 5); vis = np.clip(1 - (r - zb[a, b] - tol) / .008, 0, 1) * np.where(r - zc[a, b] > .03, .2, 1)
    uu, ww = warp(k, u, w); ins = N.map_coordinates(N.binary_erosion(M, iterations=1).astype('f4'), [ww, uu], order=1); SS[k] = ss((face - (FMIN if k in 'lr' else .14)) / .5) * vis * ins; TT[k] = samp(k, uu, ww)
# 뽑은 색을 원화 색감으로: 비슷한 색끼리 짝지은 표
def grade(a, b, w, x, sg=(.24, .1, .045), g=27):
    ix = (a * (g - 1)).round().astype(int).clip(0, g - 1); H = np.zeros((g,) * 3); T = np.zeros((g,) * 3 + (3,)); np.add.at(H, tuple(ix.T), w); np.add.at(T, tuple(ix.T), (b - a) * w[:, None]); F = np.zeros_like(T); H0 = np.minimum(H, np.quantile(H[H > 0], .8)); T *= (H0 / np.maximum(H, 1e-9))[..., None]
    for s in sg: q = s * (g - 1); h = N.gaussian_filter(H0, q); t = np.stack([N.gaussian_filter(T[..., i], q) for i in range(3)], -1) / np.maximum(h, 1e-12)[..., None]; al = np.clip(h / (h[H > 0].mean() * .12), 0, 1)[..., None]; F = F * (1 - al) + t * al
    return np.clip(x + np.stack([N.map_coordinates(F[..., i], (x * (g - 1)).T, order=1) for i in range(3)], 1), 0, 1)
a_ = np.concatenate([own[SS[k] > .5] for k in SS]); b_ = np.concatenate([TT[k][SS[k] > .5] for k in SS]); w_ = np.concatenate([SS[k][SS[k] > .5] * GAIN[k] for k in SS]); EX = grade(a_, b_, w_, own); print('뽑은 색과 원화 색 차이', np.abs(a_ - b_).mean().round(3), '바꾼 뒤', np.abs(grade(a_, b_, w_, a_) - b_).mean().round(3))
# 옷 속(축을 보고 있는 면)은 원화처럼 어둡게 한다. --in r,g,b[,축y]: 속 색
if '--in' in sys.argv:
    q = [float(x) for x in sys.argv[sys.argv.index('--in') + 1].split(',')]; INC = np.array(q[:3]); zb_ = np.linspace(v[:, 2].min(), v[:, 2].max(), 40); mid = np.array([[(np.percentile(v[m, i], 3) + np.percentile(v[m, i], 97)) / 2 for i in (0, 1)] if (m := np.abs(v[:, 2] - z) < 25).sum() > 50 else [np.nan] * 2 for z in zb_]); ok = np.isfinite(mid[:, 0]); ax = np.stack([np.interp(v[:, 2], zb_[ok], mid[ok, i]) for i in (0, 1)], 1); rd = v[:, :2] - ax; rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-6); nw = sm(ns, 25); nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-9); inn = sm(ss((-(nw[:, :2] * rd).sum(1) - .02) / .25), 8); gd = ss((EX[:, 1] - .8 * EX[:, 2] - .25) / .1) * ss((EX[:, 0] - .5) / .1) * (EX[:, 1] > .38); lu = EX.mean(1); lu = np.clip((lu + .1) / (np.median(lu[inn > .7]) + .1), .6, 1.4); k_ = (inn * (1 - gd))[:, None]; EX = EX * (1 - k_) + np.clip(INC * lu[:, None], 0, 1) * k_; print('속으로 본 점', (inn > .5).mean().round(2))
else: inn = np.zeros(nv)
# 안 보이는 곳의 명암과 윤기: 보이는 곳에서 '골과 등, 면의 방향'이 원화 밝기와 어떻게 이어지는지 배워서 채운다
def feats():
    x = v.copy(); out = []; done = 0
    for k in (6, 20, 60, 150):
        x = sm(x, k - done); done = k; d = ((v - x) * ns).sum(1); out.append(np.tanh(d / (np.abs(d).mean() * 2 + 1e-9)))
    c1, c2, c3, c4 = out; az = np.abs(ns[:, 2]); up = ns[:, 2]; nf = sm(ns, 40); nf /= np.maximum(np.linalg.norm(nf, axis=1, keepdims=True), 1e-9); al = (ns * nf).sum(1); F = [np.ones(nv), c1, c2, c3, c4, c1 * c3, c2 * c4, c2 ** 2, c3 ** 2, c4 ** 2, up, up ** 2, up * c3, up * c4, al, al ** 2, al * c3, al * c4]; o = own / np.maximum(own.max(), 1e-9); lu = o.mean(1); sa = o.max(1) - o.min(1); return np.stack(F + [q * lu for q in F] + [q * sa for q in F], 1)
SHD = float(sys.argv[sys.argv.index('--shade') + 1]) if '--shade' in sys.argv else 1.
if SHD:
    FE = feats(); a_ = np.concatenate([FE[SS[k] > .5] for k in SS]); b_ = np.concatenate([(TT[k] - EX)[SS[k] > .5] for k in SS]); w_ = np.concatenate([(SS[k] * GAIN[k])[SS[k] > .5] for k in SS]); G_ = (a_ * w_[:, None]).T @ a_; co = np.linalg.solve(G_ + np.eye(len(G_)) * np.trace(G_) / len(G_) * 1e-3, (a_ * w_[:, None]).T @ b_); pr = FE @ co; e0, e1 = b_, b_ - a_ @ co; print('명암 배우기: 설명한 비율', round(1 - (e1 ** 2).mean() / (e0 ** 2).mean(), 3)); r2 = max(1 - (e1 ** 2).mean() / (e0 ** 2).mean(), .05); pr = sm(np.clip(pr * min(1.8, 1 / np.sqrt(r2)) * SHD, -.2, .26), 3); EX = np.clip(EX + np.clip(pr, -.28, .3) * (1 - .6 * ss((inn - .3) / .4))[:, None], 0, 1)
SD = float(sys.argv[sys.argv.index('--side') + 1]) if '--side' in sys.argv else .2
WV = {}
for k in SS:  # 원화를 비춘 색이 뽑은 색과 너무 다르면(어긋난 자리) 덜 믿는다
    e = np.linalg.norm(TT[k] - EX, axis=1); q = (SS[k] > .05).astype(float); e = sm(e * q, 10) / np.maximum(sm(q, 10), .05); con = np.exp(-(e / (SD if k in 'lr' else .34)) ** 2); con = con * (1 - .8 * ss((inn - .3) / .4)) if k in 'lr' else con + (1 - con) * ss((SS[k] - .3) / .3); lo = SS[k].copy(); np.minimum.at(lo, E[:, 0], SS[k][E[:, 1]]); np.minimum.at(lo, E[:, 1], SS[k][E[:, 0]]); WV[k] = sm(lo, 3) * con
best = np.max(list(WV.values()), 0); print('원화 색을 바로 받은 점', (best > .4).mean().round(3), {k: round(float((WV[k] > .4).mean()), 3) for k in WV})
CC = sum(TT[k] * (WV[k] ** 4 * GAIN[k])[:, None] for k in WV) / np.maximum(sum(WV[k] ** 4 * GAIN[k] for k in WV), 1e-12)[:, None]
dl = np.where((best > .4)[:, None], CC - EX, 0); q = (best > .4).astype(float)  # 원화 색과의 남은 차이를 둘레로 번지게 해 경계가 안 보이게
for _ in range(60): dl = np.where((best > .4)[:, None], CC - EX, avg(dl)); q = np.where(best > .4, 1, avg(q) * .985)
EX = np.clip(EX + dl * (np.clip(q, 0, 1) * (1 - .7 * ss((inn - .3) / .4)))[:, None], 0, 1)
# 줄인 모형을 겉면에 맞춘다(안으로 꺼진 면, 얇은 천의 앞뒤가 엇갈린 곳)
def vnor(v, f): q = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); o = np.stack([sum(np.bincount(f[:, i], q[:, k], len(v)) for i in range(3)) for k in range(3)], 1); return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
lam = float(sys.argv[sys.argv.index('--lam') + 1]) if '--lam' in sys.argv else 10.; hv, hn = v.astype('f4'), n.astype('f4'); T = cKDTree(np.c_[hv, hn * lam]); BB = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [3, 3, .5], [.5, 3, 3], [3, .5, 3]], float); BB /= BB.sum(1, keepdims=True); ar = np.linalg.norm(np.cross(lv[lf[:, 1]] - lv[lf[:, 0]], lv[lf[:, 2]] - lv[lf[:, 0]]), axis=1); v0 = lv.copy(); e_ = np.unique(np.r_[lf[:, [0, 1]], lf[:, [1, 0]], lf[:, [1, 2]], lf[:, [2, 1]], lf[:, [2, 0]], lf[:, [0, 2]]], axis=0); ed = np.maximum(np.bincount(e_[:, 0], minlength=len(lv)), 1); GAP = 2.5
for it in range(14):
    fn = np.cross(lv[lf[:, 1]] - lv[lf[:, 0]], lv[lf[:, 2]] - lv[lf[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12); q = np.einsum('si,fij->fsj', BB, lv[lf]).reshape(-1, 3); nn = np.repeat(fn, 7, 0); d, j = T.query(np.c_[q, nn * lam], k=3, workers=W_); g = np.einsum('ij,ikj->ik', nn, hv[j] - q[:, None]).mean(1); g = np.where((hn[j[:, 0]] * nn).sum(1) > .3, np.clip(g, -9, 9), 0); a0 = np.abs(g).mean(); r = g; bad = 0
    if it >= 5:
        T2 = cKDTree(np.c_[q, nn * 9]); d2, j2 = T2.query(np.c_[q, -nn * 9], k=1, distance_upper_bound=20, workers=W_); ok = np.where(np.isfinite(d2))[0]; o = j2[ok]; no = nn[ok]; dv = q[ok] - q[o]; th = (dv * no).sum(1); lat = np.linalg.norm(dv - no * th[:, None], axis=1); hd = ((hv[j[ok, 0]] - hv[j[o, 0]]) * no).sum(1); m = lat < 8; want = np.clip(hd, -GAP, GAP); x = m & (((hd > .6) & (th < want)) | ((hd < -.6) & (th > want))); r = g * .3; r[ok[x]] = np.clip((want - th)[x] / 2, -5, 5) * 1.3; bad = (m & (th * hd < 0) & (np.abs(hd) > .6)).sum()
    w = np.repeat(ar, 7); num, den = np.zeros((len(lv), 3)), np.zeros(len(lv)); bw = np.tile(BB, (len(lf), 1))
    for i in range(3): vi = np.repeat(lf[:, i], 7); num += np.stack([np.bincount(vi, bw[:, i] * w * r * nn[:, k], len(lv)) for k in range(3)], 1); den += np.bincount(vi, bw[:, i] * w, len(lv))
    tot = lv + num / np.maximum(den, 1e-9)[:, None] - v0; av = np.stack([np.bincount(e_[:, 0], tot[e_[:, 1], k], len(lv)) for k in range(3)], 1) / ed[:, None]; tot = .75 * tot + .25 * av; ln = np.linalg.norm(tot, axis=1, keepdims=True); lv = v0 + tot * np.minimum(1, 9 / np.maximum(ln, 1e-9))
    if it in (0, 4, 13): print('  맞추기', it, '겉면과 차이', a0.round(2), '뒤집힌 곳', bad, '/', len(q), flush=True)
ln = vnor(lv, lf); _, j = T.query(np.c_[lv, ln * lam], k=6, workers=W_); nr = hn[j].mean(1); nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9); q = (nr * ln).sum(1) < .2; nr[q] = ln[q]
# 굽기
P = uv.copy(); P[..., 0] = P[..., 0] * SZ - .5; P[..., 1] = (1 - P[..., 1]) * SZ - .5; lo = np.floor(P.min(1) - .7).astype(int); hi = np.ceil(P.max(1) + .7).astype(int); a, b, e = P[:, 0], P[:, 1], P[:, 2]; det = (b[:, 0] - a[:, 0]) * (e[:, 1] - a[:, 1]) - (e[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]); key = (hi - lo + 1).max(1); px = [[] for _ in range(5)]
for l0, l1 in ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 9999)):
    ids = np.where((key > l0) & (key <= l1) & (np.abs(det) > 1e-9))[0]
    if not len(ids): continue
    m = int(key[ids].max()); gy, gx = np.mgrid[:m, :m]; gx, gy = gx.ravel(), gy.ravel(); ch = max(1, int(3e6 // (m * m)))
    for z in range(0, len(ids), ch):
        q = ids[z:z + ch]; X = lo[q, 0][:, None] + gx; Y = lo[q, 1][:, None] + gy; fx, fy = X - a[q, 0][:, None], Y - a[q, 1][:, None]; dt = det[q][:, None]; s = (fx * (e[q, 1] - a[q, 1])[:, None] - fy * (e[q, 0] - a[q, 0])[:, None]) / dt; t = (fy * (b[q, 0] - a[q, 0])[:, None] - fx * (b[q, 1] - a[q, 1])[:, None]) / dt; ep = .7 / np.sqrt(np.abs(dt)); ok = (s > -ep) & (t > -ep) & (s + t < 1 + ep) & (X >= 0) & (Y >= 0) & (X < SZ) & (Y < SZ); r, k = np.where(ok); [px[i].append(y) for i, y in enumerate((X[r, k], Y[r, k], q[r], s[r, k], t[r, k]))]
px, py, pt, b1, b2 = [np.concatenate(q) for q in px]; OUT = np.zeros((SZ, SZ, 3), 'f4'); cov = np.zeros((SZ, SZ), bool); print('칸', len(px), round(len(px) / SZ ** 2, 2), round(time.time() - t0, 1), flush=True); fn = np.cross(lv[lf[:, 1]] - lv[lf[:, 0]], lv[lf[:, 2]] - lv[lf[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12); q = nr[lf].mean(1); q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9); fn = np.where(((q * fn).sum(1) < .35)[:, None], q, fn)  # 뒤집힌 실오라기 면은 둘레 방향을 쓴다
for z in range(0, len(px), 1500000):
    s = slice(z, z + 1500000); q = np.clip(np.c_[1 - b1[s] - b2[s], b1[s], b2[s]], 0, 1); q /= q.sum(1, keepdims=True); I = lf[pt[s]]; x = np.einsum('ij,ijk->ik', q, lv[I]); nn = np.einsum('ij,ijk->ik', q, nr[I]) * .5 + fn[pt[s]] * .5; nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9); d, j = T.query(np.c_[x, nn * lam].astype('f4'), k=4, workers=W_); wt = 1 / (d ** 2 + .8); wt /= wt.sum(1, keepdims=True); x = x - sum((wt[:, i] * ((x - hv[j[:, i]]) * hn[j[:, i]]).sum(1))[:, None] * hn[j[:, i]] for i in range(4)); F = np.einsum('ij,ijk->ik', wt, EX[j]); C = np.zeros_like(F); Ws = np.zeros(len(F)); bs = np.zeros(len(F))
    for k in VS: g = (wt * WV[k][j]).sum(1); i = np.where(g > .02)[0]; u, w = project(ROT[k](x[i] / 1000.), cams[k], FOV); u, w = warp(k, u, w); q4 = g[i] ** 4 * GAIN[k]; C[i] += samp(k, u, w) * q4[:, None]; Ws[i] += q4; bs = np.maximum(bs, g)
    C /= np.maximum(Ws, 1e-14)[:, None]; al = ss((bs - .16) / .24)[:, None]; OUT[py[s], px[s]] = F * (1 - al) + C * al; cov[py[s], px[s]] = True
i = N.distance_transform_edt(~cov, return_distances=False, return_indices=True); OUT = OUT[i[0], i[1]].clip(0, 1); Image.fromarray((OUT * 255).round().astype('u1')).save(f'work/f/{name}_tex.png', compress_level=3); np.savez(f'work/f/{name}_fin.npz', v=lv, f=lf, uv=uv, nr=nr); print('끝', name, len(lf), round(time.time() - t0, 1))
