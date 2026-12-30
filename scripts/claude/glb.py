"""GLB 하나를 읽어 점, 면, 점 색(선형)을 준다. y가 위인 GLB를 블렌더처럼 z가 위, 앞이 -y로 바꾼다."""
import json, struct, numpy as np
def load(p):
    b = open(p, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); B = b[28 + n:]
    T = {5120: 'i1', 5121: 'u1', 5122: 'i2', 5123: 'u2', 5125: 'u4', 5126: 'f4'}; W = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
    def acc(i):
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); w = W[a['type']]; assert not v.get('byteStride') or v['byteStride'] == w * np.dtype(T[a['componentType']]).itemsize
        r = np.frombuffer(B, T[a['componentType']], a['count'] * w, o); r = r.reshape(-1, w) if w > 1 else r; return r / np.iinfo(r.dtype).max if a.get('normalized') else r
    q = J['meshes'][0]['primitives'][0]; v = acc(q['attributes']['POSITION']).astype('f8'); c = acc(q['attributes']['COLOR_0']) if 'COLOR_0' in q['attributes'] else None
    return np.c_[v[:, 0], -v[:, 2], v[:, 1]], acc(q['indices']).reshape(-1, 3).astype('i8'), c, J
