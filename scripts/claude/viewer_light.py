"""세 시안 비교 화면의 가벼운 판(20MB 안). 면은 그대로, 색 그림만 줄이고 화면에서 안 쓰는 표정 자료를 뺀다. 원본은 읽기만. 결과: out/세시안_비교/왕비님_세시안_비교_가벼운판.html"""
import base64, gzip, pathlib, json, struct, io, numpy as np
from PIL import Image
R = pathlib.Path('D:/ai-tools/queen-local3d-1229/out'); O = R / '세시안_비교'; s = (O / '왕비님_세시안_비교_한파일.html').read_text(encoding='utf-8')
CT = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; NC = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)
def light(p):
    d = p.read_bytes(); n = struct.unpack('<I', d[12:16])[0]; j = json.loads(d[20:20 + n]); B = d[28 + n:]; bv = j['bufferViews']; out = bytearray(); nv = []; mp = {}
    def put(b, **k):
        while len(out) % 4: out.append(0)
        nv.append(dict(buffer=0, byteOffset=len(out), byteLength=len(b), **k)); out.extend(b); return len(nv) - 1
    for m in j['meshes']:
        m.pop('weights', None); m.pop('extras', None)
        for q in m['primitives']: q.pop('targets', None); q['attributes'].pop('TANGENT', None)
    use = {}
    for m in j['meshes']:
        for q in m['primitives']:
            for k, a in q['attributes'].items(): use[a] = k
            if 'indices' in q: use[q['indices']] = 'I'
    for sk in j.get('skins', []):
        if 'inverseBindMatrices' in sk: use[sk['inverseBindMatrices']] = 'M'
    acc = []
    for a, k in use.items():
        A = dict(j['accessors'][a]); v = bv[A['bufferView']]; t = np.dtype(CT[A['componentType']]); c = NC[A['type']]; o = v.get('byteOffset', 0) + A.pop('byteOffset', 0); st = v.get('byteStride', t.itemsize * c); assert 'sparse' not in A
        x = np.ndarray((A['count'], c), t, B, o, (st, t.itemsize)).copy()
        if t.kind == 'f' and k != 'M': g = {'POSITION': 2 ** 14, 'NORMAL': 64}.get(k, 2 ** 13 if k.startswith('TEX') else 2 ** 8); x = (np.round(x * g) / g).astype('<f4')
        if k == 'POSITION': A['min'], A['max'] = x.min(0).tolist(), x.max(0).tolist()
        A['bufferView'] = put(x.tobytes(), target=34963 if k == 'I' else 34962); mp[a] = len(acc); acc.append(A)
    for m in j['meshes']:
        for q in m['primitives']:
            q['attributes'] = {k: mp[a] for k, a in q['attributes'].items()}
            if 'indices' in q: q['indices'] = mp[q['indices']]
    for sk in j.get('skins', []):
        if 'inverseBindMatrices' in sk: sk['inverseBindMatrices'] = mp[sk['inverseBindMatrices']]
    for im in j['images']:
        v = bv[im['bufferView']]; o = v.get('byteOffset', 0); I = Image.open(io.BytesIO(B[o:o + v['byteLength']])); w = min(2048, I.width); I = I.resize((w, I.height * w // I.width), Image.LANCZOS); b = io.BytesIO(); I.save(b, 'WEBP', quality=84, method=6); im['bufferView'] = put(b.getvalue()); im['mimeType'] = 'image/webp'
    j.pop('animations', None); j['accessors'] = acc; j['bufferViews'] = nv; j['buffers'] = [dict(byteLength=len(out))]; J = json.dumps(j, ensure_ascii=False, separators=(',', ':')).encode(); J += b' ' * (-len(J) % 4); out += b'\0' * (-len(out) % 4)
    return struct.pack('<4sII', b'glTF', 2, 28 + len(J) + len(out)) + struct.pack('<I4s', len(J), b'JSON') + J + struct.pack('<I4s', len(out), b'BIN\0') + bytes(out)
for i, f in enumerate(('1_챠라쿠루_v5', '2_Pixal3D_v4', '3_Pixal3D_파츠판_v4'), 1):
    a = s.index(f'id="GLB_{i}">') + len(f'id="GLB_{i}">'); b = s.index('</script>', a); g = gzip.compress(light(R / f'세시안_GLB/{f}.glb'), 9); print(f, round(len(g) / 2 ** 20, 1), 'MB'); s = s[:a] + base64.b64encode(g).decode() + s[b:]
a = s.index('data:image/png;base64,'); b = s.index('"', a); I = Image.open('D:/ai-tools/queen-local3d-1229/ref/queen_original.png').convert('RGB'); t = io.BytesIO(); I.save(t, 'WEBP', quality=92, method=6); s = s[:a] + 'data:image/webp;base64,' + base64.b64encode(t.getvalue()).decode() + s[b:]
s = s.replace('<title>왕비님 세 시안 비교</title>', '<title>왕비님 세 시안 비교 (가벼운 판)</title>'); p = O / '왕비님_세시안_비교_가벼운판.html'; p.write_text(s, encoding='utf-8'); print(round(p.stat().st_size / 2 ** 20, 2), 'MB')
