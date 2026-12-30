"""python measure.py <trial> : front view against the artwork, from the exported GLBs, plus file checks."""
import sys, struct, json, hashlib
from common import *
def glb(path):
    r = open(path, 'rb').read(); n = struct.unpack('<I', r[12:16])[0]; j = json.loads(r[20:20 + n]); b = r[28 + n:]
    def acc(i):
        a = j['accessors'][i]; w = j['bufferViews'][a['bufferView']]; t = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']]
        c = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]; s = np.dtype(t).itemsize; st = w.get('byteStride', c * s)
        return np.ndarray((a['count'], c), t, b, w.get('byteOffset', 0) + a.get('byteOffset', 0), (st, s))
    out, tri = {}, 0
    for nd in j['nodes']:
        if 'mesh' in nd:
            for p in j['meshes'][nd['mesh']]['primitives']:
                f = acc(p['indices']).reshape(-1, 3).astype(int); tri += len(f)
                v = acc(p['attributes']['POSITION']).astype(float)[:, [0, 2, 1]] * [1, -1, 1] / UNIT + ORIGIN
                out[nd['name']] = (v, f)
    return out, tri, len(j['materials']), len(j['images'])
def width(ps, h, half=34):
    xs = []
    for v, f in ps:
        t = v[f]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); z = e[:, :, 2] + h; e = e[(z[:, 0] > 0) != (z[:, 1] > 0)]
        if len(e):
            a, b = e[:, 0], e[:, 1]; p = a + ((-h - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None] * (b - a); xs.append(p[(np.abs(p[:, 0] - 420.5) < half) & (p[:, 1] > -40)][:, 0])
    x = np.concatenate(xs) if xs else np.array([])
    return (round(float(x.min()), 1), round(float(x.max()), 1), round(float(np.ptp(x)), 1)) if len(x) else None
res = {}
for tag, p, neck, trim in [('J', J / 'Queen_NoRose_150k.glb', 'Continuous throat', 'Collar braid'), (sys.argv[1], OUT / f'trial_{sys.argv[1]}/Queen_NoRose_150k.glb', 'Neck', 'Collar edge')]:
    G, tri, nm, ni = glb(p)
    key = lambda n: next(k for k in G if k.startswith(n))
    N, T = G[key(neck)], G[key(trim)]
    res[tag] = dict(triangles=tri, meshes=len(G), materials=nm, images=ni, collar_top_row=round(-T[0][:, 2].max(), 1),
                    v_bottom_row=round(-T[0][:, 2].min(), 1), collar_x=[round(T[0][:, 0].min(), 1), round(T[0][:, 0].max(), 1)],
                    neck_width={h: width([N], h) for h in (212, 214, 217, 220, 224, 228)}, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    if tag != 'J':
        v = N[0]
        c = v[(-v[:, 2] > 212)]
        inner = []
        for q in c:
            d = T[0]; a = np.arctan2(d[:, 1] + 5, d[:, 0] - 421.5); b = np.arctan2(q[1] + 5, q[0] - 421.5); m = np.abs((a - b + np.pi) % (2 * np.pi) - np.pi) < .15; m &= np.abs(d[:, 2] - q[2]) < 5
            if m.any(): inner.append(np.hypot(d[m, 0] - 421.5, d[m, 1] + 5).min() - np.hypot(q[0] - 421.5, q[1] + 5))
        res[tag]['min_gap_neck_to_lining'] = round(min(inner), 2) if inner else None
res['artwork'] = dict(collar_top_row=216.8, v_bottom_row=241.5, collar_x=[391.8, 449.9], neck_width=44, note='read from the 832x1216 artwork at 8x enlargement, about 1 px')
(OUT / 'measure.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf8')
print(json.dumps(res, ensure_ascii=False, indent=None))
