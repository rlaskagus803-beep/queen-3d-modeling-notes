# ---------- 손과 소매: 손목은 소매 가운데로 가늘게 넣고, 엄지 뿌리는 끝단 밖에 둔다. 단추는 소매 겉에 붙인다
HV = O['Hands']['v'].copy(); B_ = O['Buttons']['v']; keep = []
for sg, nm in ((1, 'Sleeve_L'), (-1, 'Sleeve_R')):
    v = O[nm]['v']; c = v[v[:, 2] < -520].mean(0); c2 = v[(v[:, 2] < -430) & (v[:, 2] > -500)].mean(0); ax = (c - c2) / np.linalg.norm(c - c2); e1 = np.array([sg, 0, 0.]); e1 -= ax * (e1 @ ax); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1); e2 *= np.sign(-e2[1])  # e1 = 엄지 쪽(바깥), e2 = 앞쪽
    cyl = lambda q: (lambda d: ((d @ ax), np.arctan2(d @ e2, d @ e1), np.hypot(d @ e1, d @ e2)))(q - c)
    s = sample(O[nm], 8); t, h, r = cyl(s); NB = 48; b = ((h + np.pi) / (2 * np.pi) * NB).astype(int) % NB; rim = np.array([t[(b == k)].max() for k in range(NB)]); rim = ND.median_filter(rim, 5, mode='wrap'); ti = rim[b] - t; m = (ti > 1) & (ti < 16) & (r > 14); rin = np.array([np.percentile(r[m & (b == k)], 3) for k in range(NB)]); rout = np.array([np.percentile(r[m & (b == k)], 97) for k in range(NB)]); rin = ND.gaussian_filter1d(ND.minimum_filter1d(rin, 3, mode='wrap'), 1, mode='wrap'); print(nm, '끝단 t', rim.min().round(), rim.max().round(), '안 반지름', rin.min().round(), rin.max().round(), '겉', rout.min().round(), rout.max().round())
    per = lambda A, h: np.interp((h + np.pi) / (2 * np.pi) * NB - .5, np.arange(-1, NB + 1), np.r_[A[-1], A, A[0]])
    k = HV[:, 0] * sg > 0; q = HV[k] + ax * SH; t, h, r = cyl(q); m = (t > rim.mean() - 6) & (t < rim.mean() + 6) & (np.abs((q - c) @ e1 - np.median((q - c)[(t > rim.mean() - 6) & (t < rim.mean() + 6)] @ e1)) < 24); off = ((q[m] - c) - np.outer((q[m] - c) @ ax, ax)).mean(0); print('손목 어긋남', off.round(1)); q = q - off * .8
    t, h, r = cyl(q); lim = per(rin, h) * .74; g = t - per(rim, h); lim = np.where(g < 0, lim * (1 - .12 * ss(-g / 18)), lim + np.maximum(g, 0) * 2.2 + 60 * ss((g - 5) / 14)); rn = np.where(r > lim * .8, lim * .8 + (lim * .2) * np.tanh((r - lim * .8) / (lim * .2)), r); q = q + (((q - c) - np.outer(t, ax)) * (rn / np.maximum(r, 1e-6) - 1)[:, None]); print('안으로 넣은 점', int((r - rn > .3).sum()), '가장 많이', (r - rn).max().round(1)); HV[k] = q
    a = np.radians(38); n = np.cos(a) * e1 + np.sin(a) * e2; s = sample(O[nm], 8); t, h, r = cyl(s)
    for d in (7, 18, 29): tt = per(rim, a) - d; m = (np.abs(t - tt) < 3) & (np.abs(h - a) < .16); keep.append((c + ax * tt + n * (r[m].max() + .2), n))
O['Hands']['v'] = HV; O['Hands']['nr'] = normals(HV, np.asarray(O['Hands']['f'])) if O['Hands'].get('nr') is not None else None
# 단추 한 개 = 똑같은 점 묶음. 뒤쪽 여섯 개가 소매 단추다
assert len(B_) == 770 + 420, len(B_); N_ = O['Buttons']['nr'].copy(); BV = B_.copy()
for i, (p, n) in enumerate(keep):
    k = slice(770 + i * 70, 840 + i * 70); q = B_[k]; m = q.mean(0); w0 = np.array([0, -1., 0]); x = np.cross(w0, n); s_, c_ = np.linalg.norm(x), w0 @ n; x /= s_ + 1e-9; Kx = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]]); M = np.eye(3) + s_ * Kx + (1 - c_) * Kx @ Kx; BV[k] = (q - m) @ M.T + p; N_[k] = N_[k] @ M.T
O['Buttons'].update(v=BV, nr=N_)
