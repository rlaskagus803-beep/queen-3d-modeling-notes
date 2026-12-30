import struct, json
import numpy as np
from pathlib import Path
from common import *
def glb(path):
    r = open(path, 'rb').read(); n = struct.unpack('<I', r[12:16])[0]; j = json.loads(r[20:20 + n]); b = r[28 + n:]
    def acc(i):
        a = j['accessors'][i]; w = j['bufferViews'][a['bufferView']]; t = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']]
        c = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]; s = np.dtype(t).itemsize; st = w.get('byteStride', c * s)
        return np.ndarray((a['count'], c), t, b, w.get('byteOffset', 0) + a.get('byteOffset', 0), (st, s))
    out = {}
    for nd in j['nodes']:
        if 'mesh' in nd:
            for p in j['meshes'][nd['mesh']]['primitives']:
                out.setdefault(nd['name'], []).append((acc(p['attributes']['POSITION']).astype(float), acc(p['indices']).reshape(-1, 3).astype(int)))
    return out
def cut(v, f, h, half):
    t = v[f]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); z = e[:, :, 2] + h
    e = e[(z[:, 0] > 0) != (z[:, 1] > 0)]
    if not len(e): return None
    a, b = e[:, 0], e[:, 1]; p = a + ((-h - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None] * (b - a); p = p[np.abs(p[:, 0] - 420) < half]
    return (p.min(0), p.max(0)) if len(p) else None
G = glb('/tmp/refs/3.glb') if Path('/tmp/refs/3.glb').exists() else None
P = {}
for k in ('Top', 'Neck', 'Head'):
    v, f = G[k][0]; q = v[:, [0, 2, 1]].copy(); q[:, 1] *= -1
    q = q / UNIT + [422.6, 0, -1215]; P['parts ' + k] = (q, f)
U = load(PUB / 'models/upper.npz'); P['ours Top before D'] = (U['v'], U['f'])
for k, (v, f) in P.items():
    print(k, v.min(0).round(1), v.max(0).round(1))
    for h in range(212, 276, 4):
        c = cut(v, f, h, 60)
        if c: print('  %d x %.1f..%.1f y %.1f..%.1f' % (h, c[0][0], c[1][0], c[0][1], c[1][1]))
