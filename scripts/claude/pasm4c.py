# 붉은 치마와 코트 옆단의 색을 원화의 같은 자리 원단 색에 맞춘다(밝기 순서대로 짝지음). 검은 가죽, 금색, 가슴 띠는 건드리지 않는다
_s = open('scripts/pasm3.py', encoding='utf-8').read(); exec(_s[_s.index('def texels('):_s.index('BI = np.asarray')])
_F = np.asarray(Image.open('work/p/_front1.png').convert('RGB')).astype('f8') if not __import__('os').path.exists('work/f/front_v3.png') else np.asarray(Image.open('work/f/front_v3.png').convert('RGB')).astype('f8'); Image.fromarray(_F.astype('u1')).save('work/f/front_v3.png')
_red = lambda c: (c[..., 0] > 1.7 * c[..., 1]) & (c[..., 0] > 1.6 * c[..., 2]) & (c[..., 0] > 30) & (c[..., 1] < 110); _y, _x = np.mgrid[:1216, :832]; _d = np.abs(_x - 422)
def curve(rg):  # 모형 밝기 → 원화 색
    qs = np.linspace(.02, .985, 26); m = np.sort(lum(_F[rg & _red(_F)])); a = ART[rg & _red(ART)]; a = a[np.argsort(lum(a))]; k = len(a); lm = np.maximum.accumulate(np.array([m[int(q * len(m))] for q in qs]) + np.arange(26) * 1e-3); ca = np.stack([a[int(max(q - .015, 0) * k):int(min(q + .015, 1) * k) + 1].mean(0) for q in qs]); ca = ND.gaussian_filter1d(ca, 1.0, axis=0, mode='nearest'); lm = np.r_[0, lm, lm[-1] + 90]; ca = np.r_[[ca[0] * .25], ca, [ca[-1] * .55 + np.array([250, 120, 125.]) * .45]]; return lambda c: np.stack([np.interp(lum(c), lm, ca[:, i]) for i in range(3)], -1)
_cf = curve((_y > 500) & (_y < 640) & (_d < 70)); _cp = curve((_y > 600) & (_y < 1000) & (_d > 105))
for n, cv, sv in (('Skirt', _cf, 'work/f/g_fskirt_v4.png'), ('Coat', _cp, 'work/f/g_fcoat_v4.png')):
    q = O[n]; T = np.asarray(Image.open(q['img']).convert('RGB')).astype('f4').copy(); r_, c_, p_, n_ = texels(dict(v=q['v'], f=np.asarray(q['f']), uv=np.asarray(q['uv'])), T.shape[0]); c = T[r_, c_].astype('f8'); w = ss((c[:, 0] / (c[:, 1] + 6) - 1.45) / .45) * ss((c[:, 0] / (c[:, 2] + 6) - 1.35) / .4)
    if n == 'Skirt': fr_ = ss((-655 - p_[:, 2]) / -25) * ss((40 - p_[:, 1]) / 30); w = w * (.72 + .28 * fr_)
    else: w = w * .85 * ss((-470 - p_[:, 2]) / 30)
    T[r_, c_] = c * (1 - w[:, None]) + cv(c) * w[:, None]; dn = np.zeros(T.shape[:2], bool); dn[r_, c_] = 1; d, (i, j) = ND.distance_transform_edt(~dn, return_indices=True); m = (d > 0) & (d < 4); T[m] = T[i[m], j[m]]; Image.fromarray(T.clip(0, 255).astype('u1')).save(sv, compress_level=3); q['img'] = sv; print(n, '칠한 칸', len(r_), '붉은 비율', round(float((w > .3).mean()), 2))
