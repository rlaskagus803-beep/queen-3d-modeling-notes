# 소매 금띠: 흐려진 곳을 같은 금색으로 잇는다. 금색 칸으로 띠의 가운데선을 둘레마다 구하고, 그 폭 안은 밝기에 맞는 금색으로 칠한다
q = O['Sleeve_L']; T = np.asarray(Image.open(q['img']).convert('RGB')).astype('f4').copy(); r_, c_, p_, n_ = texels(dict(v=q['v'], f=np.asarray(q['f']), uv=np.asarray(q['uv'])), T.shape[0]); c = T[r_, c_].astype('f8'); gd = (c[:, 0] - c[:, 2] > 60) & (c[:, 0] > 110); g = p_[gd]; ce = g.mean(0); W_ = np.linalg.svd(g[:: max(len(g) // 20000, 1)] - ce, full_matrices=False)[2]; ax_ = W_[2] * np.sign(-W_[2][2]); t = (p_ - ce) @ ax_; an = np.arctan2((p_ - ce) @ W_[1], (p_ - ce) @ W_[0]); rd = np.hypot((p_ - ce) @ W_[1], (p_ - ce) @ W_[0]); tg = t[gd]; print('금띠 t', np.percentile(tg, [1, 10, 30, 50, 70, 90, 99]).round(1))
h, ed_ = np.histogram(tg, 60, (-14, 14)); cl = tg > 0; b = ((an + np.pi) / (2 * np.pi) * 48).astype(int) % 48; C_ = []
for s in (0, 1):
    cc_ = np.full(48, np.nan); m = gd & ((t > 0) == bool(s)) & (np.abs(t) < 13)
    for i in range(48):
        k = m & (b == i)
        if k.sum() > 40: cc_[i] = np.median(t[k])
    ok = np.isfinite(cc_); cc_ = np.interp(np.arange(48), np.nonzero(ok)[0], cc_[ok], period=48); C_.append(ND.gaussian_filter1d(ND.median_filter(cc_, 5, mode='wrap'), 1.5, mode='wrap'))
bb_ = ((an + np.pi) / (2 * np.pi) * 48) - .5; GP = pal(c[gd]) if 'pal' in globals() else ramp_of(c[gd]); lg = lum(GP); tot = np.zeros(len(t))
for s in (0, 1):
    cen = np.interp(bb_, np.arange(48), C_[s], period=48); dl = t - cen; m = gd & (np.abs(dl) < 6); hw = np.percentile(np.abs(dl[m]), 88); w = 1 - ss((np.abs(dl) - hw) / 1.0); out = rd > np.percentile(rd[gd], 5) - 4; w = w * out; tot = np.maximum(tot, w); print('띠', s, '반폭', hw.round(2))
val = np.interp(lum(c), [20, 45, 70, 100, 140, 190], [.18, .34, .5, .62, .78, .97]) * 23; gc = np.stack([np.interp(val, np.arange(24), GP[:, k]) for k in range(3)], -1); w = tot[:, None]; T[r_, c_] = c * (1 - w) + gc * w; print('이어 칠한 칸', int(((w[:, 0] > .5)).sum()), '원래 금색', int(gd.sum())); Image.fromarray(T.clip(0, 255).astype('u1')).save('work/f/g_fsleeve_v4.png', compress_level=3)
for n in ('Sleeve_L', 'Sleeve_R'): O[n]['img'] = 'work/f/g_fsleeve_v4.png'
