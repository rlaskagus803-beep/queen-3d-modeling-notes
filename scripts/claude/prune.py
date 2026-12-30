"""hidden.py가 찾은 '어디서도 안 보이는 면'만 뺀다. 빼기 전 것은 asm_full.pkl로 남긴다."""
import pickle, numpy as np, shutil
shutil.copy('work/f/asm.pkl', 'work/f/asm_full.pkl'); O = pickle.load(open('work/f/asm.pkl', 'rb')); H = np.load('work/f/hid.npz')
for k in H.files:
    if k == 'Head': continue  # 눈꺼풀이 숨어 있어 얼굴은 빼지 않는다
    p = O[k]; f = np.asarray(p['f']); assert len(f) == len(H[k]); q = ~H[k]; f = f[q]; u, i = np.unique(f.ravel(), return_inverse=True); p['f'] = i.reshape(-1, 3); p['uv'] = np.asarray(p['uv'])[q]; p['v'] = np.asarray(p['v'])[u]
    if p.get('nr') is not None: p['nr'] = np.asarray(p['nr'])[u]
    for a in (p.get('keys') or {}): p['keys'][a] = np.asarray(p['keys'][a])[u]
pickle.dump(O, open('work/f/asm.pkl', 'wb')); print('면', sum(len(p['f']) for p in O.values()))
