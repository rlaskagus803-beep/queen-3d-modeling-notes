"""부품을 펼쳐 놓은 그림용 묶음과 눈 끼우기 전후 묶음을 만든다"""
import pickle, numpy as np
P = pickle.load(open('work/p/queen2.pkl', 'rb')); F = [k for k in P if k[:4] == 'Face']
for n, ks in (('e0', ['Head']), ('e1', ['Head'] + F)): pickle.dump({k: P[k] for k in ks}, open(f'work/p/q_{n}.pkl', 'wb'))
G = [[('왕관', ['Crown']), ('머리통', ['Head']), ('눈알, 속눈썹, 눈썹, 입', F), ('앞머리', ['hairA']), ('올림머리', ['Bun_L', 'Bun_R']), ('말린 곱슬', ['Curls']), ('속머리', ['Locks'])], [('상체', ['Torso']), ('몸, 팔, 치마, 장화', ['Body']), ('긴 뒷머리', ['hairB']), ('안감, 틈막이', ['Lining', 'Slit'])], [('단추', ['Buttons']), ('귀걸이', ['Earrings'])]]
O, L, y = {}, [], 0
P['Bun_R']['v'] = P['Bun_R']['v'] - [P['Bun_R']['v'][:, 0].min() - P['Bun_L']['v'][:, 0].max() - 15, 0, 0]
def put(nm, ks, x, y, s):
    ks = [k for k in ks if k in P]; v = np.vstack([P[k]['v'] for k in ks]); lo, hi = v.min(0), v.max(0)
    for k in ks: p = dict(P[k]); p.pop('keys', None); p['v'] = (p['v'] - [lo[0], 0, hi[2]]) * s + [x, 0, -y]; O[k] = p
    w, h = (hi[0] - lo[0]) * s, (hi[2] - lo[2]) * s; L.append((nm, x + w / 2, y + h)); return w, h
for row in G[:2]:
    x, hs = 0, []
    for nm, ks in row: w, h = put(nm, ks, x, y, 2. if nm[:2] == '눈알' else 1.); x += w + 55; hs.append(h)
    y += max(hs) + 70
put('단추', ['Buttons'], 1990, 40, 1.); put('귀걸이', ['Earrings'], 1700, 60, 1.)
pickle.dump(O, open('work/p/q_sp.pkl', 'wb')); pickle.dump((L, y), open('work/p/q_sp_l.pkl', 'wb')); a = np.vstack([p['v'] for p in O.values()]); print(a.min(0).round(), a.max(0).round())
