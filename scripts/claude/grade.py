"""플로우 원화의 색감을 제작자 원화의 색감에 맞춘다. 밝기 순서는 그대로 두고(광택 유지) 금발, 분홍, 살, 검은 가죽의 색만 옮긴다. 결과 work/f/g_이름.png"""
import sys, numpy as np; from PIL import Image
ss = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1)); LW = np.array([.3, .55, .15])
TG = dict(blond=[[98, 44, 14], [158, 84, 38], [224, 156, 116], [252, 206, 180], [255, 240, 226]], pink=[[120, 34, 58], [176, 68, 98], [238, 147, 185], [254, 208, 233], [255, 240, 250]], skin=[[150, 78, 66], [226, 158, 150], [250, 198, 196], [255, 221, 220], [255, 244, 242]], gold=[[52, 26, 6], [128, 78, 26], [190, 134, 56], [236, 190, 104], [255, 240, 192]], redcoat=[[26, 6, 6], [58, 12, 12], [116, 24, 27], [168, 42, 48], [226, 118, 124]], legskin=[[120, 62, 56], [186, 120, 114], [228, 168, 162], [248, 206, 203], [255, 234, 231]], leather=[[6, 3, 3], [22, 14, 14], [46, 34, 35], [96, 74, 76], [205, 188, 190]], red=[[34, 4, 4], [76, 11, 10], [142, 24, 27], [190, 40, 46], [242, 130, 136]])
def ramp(x, w, tg, keep):
    l = x @ LW; o = np.argsort(l[::7]); a = l[::7][o]; c = np.cumsum(w[::7][o]); c /= c[-1]; q = [.01, .12, .5, .88, .995]; k = np.interp(q, c, a); k = np.maximum.accumulate(k + np.arange(5) * .5); s = np.stack([[(x[::7][o] * w[::7][o][:, None] * (e := np.exp(-((a - t) / 9) ** 2))[:, None]).sum(0) / np.maximum((w[::7][o] * e).sum(), 1e-6)][0] for t in k]); T = np.array(tg, float); f = lambda C: np.stack([np.interp(l, k, C[:, i]) for i in range(3)], 1); return f(T) + keep * (x - f(s))
for n in sys.argv[1:]:
    I = np.asarray(Image.open(f'work/f/{n}_tex.png').convert('RGB')).astype('f4')
    if n.startswith('fleg'):  # 무릎 언저리의 작은 얼룩을 둘레 살색으로 메운다
        from scipy import ndimage as N
        sk = ((I[..., 0] > 150) & (I[..., 1] > .6 * I[..., 0]) & (I[..., 0] - I[..., 2] > 4)).astype('f4'); G = lambda a, q: N.gaussian_filter(a, q); m = G(sk, 26); bad = N.binary_dilation((sk < .5) & (m > .62), iterations=5); lo = np.stack([G(I[..., i] * sk, 14) / np.maximum(G(sk, 14), 1e-3) for i in range(3)], -1); w = G(bad.astype('f4'), 2)[..., None]; I = I * (1 - w) + lo * w; print('메운 곳', bad.mean())
    if n.startswith('fbun'):  # 진주 줄 바깥의 머리에 묻은 진주색을 같은 밝기의 금발로
        from PIL import ImageDraw; from scipy import ndimage as N
        L = np.load(f'work/f/{n}_fin.npz'); S = I.shape[0]; M = Image.new('L', (S, S)); D = ImageDraw.Draw(M); fx = L['v'][L['f']][..., 0].min(1); [D.polygon([(a * S, (1 - b) * S) for a, b in u], fill=255) for u in L['uv'][fx > -75]]; m = N.binary_dilation(np.asarray(M) > 0, iterations=3); r_, b_ = I[..., 0], I[..., 2]; l = I @ LW; w = N.gaussian_filter((m & (r_ - b_ < 52)).astype('f4'), 1.5)[..., None]; K = [40, 90, 130, 170, 205, 235]; T = np.array([[84, 58, 30], [142, 106, 62], [180, 144, 92], [214, 182, 126], [236, 208, 154], [250, 230, 184]], float); y = np.stack([np.interp(l, K, T[:, i]) for i in range(3)], -1); I = (I + (y - I) * w).astype('f4'); print('진주색 지운 곳', float(w.mean()))
    x = I.reshape(-1, 3); r, g, b = x.T; mx, mn = x.max(1), x.min(1); lu = x @ LW; gr = g / np.maximum(r, 1); br = b / np.maximum(r, 1); C = []
    if n.startswith('fhair'): p = ss((b - g + 12) / 24); C = [('blond', 1 - p, .45, 1.), ('pink', p, .5, .9)]
    elif n.startswith('fbun'): C = [('blond', ss((r - b - 30) / 26), .45, 1.)]
    else:
        skin = ss((gr - .56) / .1) * ss((br - .55) / .09) * ss((r - 120) / 40) * ss((r - b - 6) / 12); le = (1 - ss((mx - mn - 26) / 24)) * (1 - ss((lu - 165) / 40)) * (1 - skin); red = ss((.42 - gr) / .1) * ss((mx - mn - 34) / 24); C = [('leather', le, .5, .8)] if n[:4] != 'fski' else []
        if n[:4] in ('ftop', 'fleg'): C.append(('skin' if n[:4] == 'ftop' else 'legskin', skin, .6, .85))
        if n[:4] in ('fski', 'fcoa'): C.append(('red' if n[:4] == 'fski' else 'redcoat', red, .35, 1.))
        if n[:4] in ('fcoa', 'flap', 'fsle', 'ftop'): C.append(('gold', ss((gr - .6) / .08) * (1 - ss((gr - .94) / .05)) * ss((mx - mn - 38) / 22) * ss((.72 - br) / .1) * (1 - skin), .4, .9))
    if n.startswith('ftop'):  # 살 가까이의 갈색 그늘은 금테가 아니다
        from scipy import ndimage as N
        k = N.gaussian_filter((skin.reshape(I.shape[:2])).astype('f4'), 14).ravel(); C = [(q, w * (1 - ss((k - .2) / .2)) if q == 'gold' else w, e, m_) for q, w, e, m_ in C]
    y = x.copy()
    for k, w, keep, amt in C:
        if w.sum() > 500: y += (ramp(x, w, TG[k], keep) - x) * (w * amt)[:, None]
    Image.fromarray(y.clip(0, 255).round().astype('u1').reshape(I.shape)).save(f'work/f/g_{n}.png', compress_level=3); print(n, [(k, round(float(w.mean()), 2)) for k, w, *_ in C], flush=True)
