import sys, json, pickle, numpy as np; sys.path.insert(0, 'scripts')
from camfit import project
P = pickle.load(open('work/face3.pkl', 'rb'))
for k, p in P.items(): v = p['v']; print(k, len(v), v.min(0).round(4), v.max(0).round(4))
H = P['Head']['v']; f = H[(np.abs(H[:, 0]) < .02)]; e = [P['Iris_' + s]['v'].mean(0) for s in 'LR']; print('눈', e)
fr = f[f[:, 1] < f[:, 1].min() + .12]; print('앞면 가운데', fr[np.argsort(fr[:, 2])][:6])
for n in ('hairA', 'hairB', 'body7', 'torso', 'crown', 'bun'):
    v = np.load(f'work/p/{n}_dense.npz')['v']; print(n, v.min(0).round(3), v.max(0).round(3))
