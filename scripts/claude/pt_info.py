"""파츠와 v4 부품의 크기, 높이별 폭과 깊이를 잰다."""
import sys, pickle, numpy as np
for n in sys.argv[1:]:
    if n.startswith('v4:'): _, fl, k = n.split(':'); v = np.asarray(pickle.load(open(f'work/v3/save_v4/{fl}.pkl', 'rb'))[k]['v'], float)
    else: v = np.load(f'work/f/{n}_{"fin" if __import__("os").path.exists(f"work/f/{n}_fin.npz") else "dense"}.npz')['v'].astype(float)
    lo, hi = v.min(0), v.max(0); print(n, len(v), 'x', lo[0].round(), hi[0].round(), 'y', lo[1].round(), hi[1].round(), 'z', lo[2].round(), hi[2].round())
    for t in np.linspace(.98, .02, 13): z = lo[2] + (hi[2] - lo[2]) * t; m = np.abs(v[:, 2] - z) < (hi[2] - lo[2]) * .025; q = v[m]; print('  z %6.0f' % z, 'x %6.0f %6.0f  y %6.0f %6.0f' % (q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()) if m.sum() else '-')
