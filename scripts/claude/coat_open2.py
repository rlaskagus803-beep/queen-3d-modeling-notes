"""코트 앞섶 뒤에 막처럼 생긴 가짜 앞벽을 떼어 코트를 진짜로 연다. 결과 work/f/fcoat_11_open2.npz"""
import sys; sys.path.insert(0, 'scripts'); sys.dont_write_bytecode = True; import glb, numpy as np; from PIL import Image, ImageDraw
v, f, c, _ = glb.load('work/pixalmv_fcoat_11_1536.glb'); v = v * 1000.; x, y, z = np.abs(v[:, 0]), v[:, 1], v[:, 2]; Z = [-470, -386, -331, -222, -114, -5, 104, 213, 322, 350]; xr = np.interp(z, Z, [335, 315, 306, 266, 218, 200, 178, 146, 122, 105]); ys = np.interp(z, Z, [-190, -200, -192, -180, -172, -165, -157, -152, -152, -150]) + np.interp(z, Z, [0, 0, 0, 0, 0, 4, 10, 20, 24, 24]) * np.clip(x / xr, 0, 1) ** 2
rm = (y < -55) & (y > ys) & (x < xr) & (z < 350); rm |= (z >= 335) & (x < 36) & (y < -60); k = ~rm[f].any(1)
import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components as cc
F = f[k]; l = cc(sp.coo_matrix((np.ones(len(F) * 2), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), (len(v),) * 2), directed=False)[1]; ct = np.bincount(l[F[:, 0]], minlength=len(v)); F = F[ct[l[F[:, 0]]] > 4000]; print('떼어 낸 면', len(f) - len(F), '남은 덩어리', sorted(ct[ct > 500])[::-1][:6]); np.savez('work/f/fcoat_11_open2.npz', v=v, f=F, v_=v, c_=c[:, :3])
us = np.unique(F); w = v[us]; q = np.clip(c[us, :3], 0, 1) ** (1 / 2.2); o = Image.new('RGB', (6 * 330, 3 * 330), 'white'); d = ImageDraw.Draw(o)
for i, h in enumerate(np.linspace(485, -440, 18)):
    m = np.abs(w[:, 2] - h) < 1.6; X0 = (i % 6) * 330; Y0 = (i // 6) * 330
    for (a, b), e in zip(w[m, :2], q[m]): X, Y = X0 + 165 + a * .35, Y0 + 165 + b * .35; d.rectangle((X, Y, X + 1, Y + 1), fill=tuple((e * 255).astype(int)))
    d.text((X0 + 4, Y0 + 4), f'z={h:.0f}', fill='blue')
o.save('work/p/_x.png')
