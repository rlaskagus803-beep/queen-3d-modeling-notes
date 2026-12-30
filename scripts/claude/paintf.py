"""앞에서 보이는 곳은 입력 앞그림의 색을 그대로 입히고, 안 보이는 곳은 모형 색을 살색에 맞게 고친다. 원래 GLB는 건드리지 않는다.
인자: glb 앞그림 각도 출력glb [편 glb: 색은 원래 자리에서 고르고 모양만 이것으로]. 눈과 눈썹이 뭉개지지 않게 앞면만 면을 네 배로 나눈다."""
import sys, json, struct, numpy as np, glb
from PIL import Image
from scipy import ndimage as N
from scipy.spatial import cKDTree
from camfit import fit, project
src, img, fov, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
v, f, c, _ = glb.load(src); v2 = glb.load(sys.argv[5])[0] if len(sys.argv) > 5 else v; c = c[:, :3].astype('f8'); import os
if os.path.exists(src[:-4] + '.cam.json'): p, iou = json.load(open(src[:-4] + '.cam.json')), 0
else: p, iou = fit(v, img, fov); print('겹침', round(float(iou), 4), '카메라', [round(float(x), 2) for x in p])
def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); o = np.zeros_like(v)
    for i in range(3): np.add.at(o, f[:, i], n)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
cam = np.array([0, -p[0], 0.])
def seen(v, n):
    u, w = project(v, p, fov); d = v - cam; r = np.linalg.norm(d, axis=1); face = -(n * d).sum(1) / r; G = 512; a, b = (w * G / 1024).astype(int).clip(0, G - 1), (u * G / 1024).astype(int).clip(0, G - 1)
    z = np.full((G, G), 9e9); np.minimum.at(z, (a, b), r); z = N.minimum_filter(z, 7); return u, w, np.clip((face - .26) / .3, 0, 1) * (r < z[a, b] + .022)
n = normals(v, f); sgn = 1
if (n * v).sum(1).mean() < 0: n = -n; sgn = -1
u, w, s = seen(v, n)
big = (s[f] > .3).all(1); F = f[big]; E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); K, inv = np.unique(E[:, 0] * len(v) + E[:, 1], return_inverse=True); a, b = K // len(v), K % len(v); m = len(F); i0, i1, i2 = (inv[:m] + len(v), inv[m:2 * m] + len(v), inv[2 * m:] + len(v))
v2 = np.r_[v2, (v2[a] + v2[b]) / 2]; v = np.r_[v, (v[a] + v[b]) / 2]; c = np.r_[c, (c[a] + c[b]) / 2]; f = np.r_[f[~big], np.c_[F[:, 0], i0, i2], np.c_[i0, F[:, 1], i1], np.c_[i2, i1, F[:, 2]], np.c_[i0, i1, i2]]; n = normals(v, f) * sgn; u, w, s = seen(v, n)
A = np.asarray(Image.open(img).convert('RGB')).astype('f8') / 255; M = N.binary_erosion(N.binary_fill_holes(A.max(2) > .05), iterations=5); k = N.distance_transform_edt(~M, return_distances=False, return_indices=True); A = A[k[0], k[1]]  # 가장자리 바깥은 안쪽 색으로 채운다
A = np.where(A <= .04045, A / 12.92, ((A + .055) / 1.055) ** 2.4)
x, y = (u - .5).clip(0, 1022.99), (w - .5).clip(0, 1022.99); xi, yi = x.astype(int), y.astype(int); tx, ty = (x - xi)[:, None], (y - yi)[:, None]
t = (A[yi, xi] * (1 - tx) + A[yi, xi + 1] * tx) * (1 - ty) + (A[yi + 1, xi] * (1 - tx) + A[yi + 1, xi + 1] * tx) * ty
ch = json.load(open('part/head/feat.json'))['chin']; cz = (w > ch[0]) & (v[:, 1] < ch[1]); s = np.where(cz, 0, s)  # 턱 끝에 목 그늘이 묻지 않게
good = s > .8; skin = good & (t[:, 0] > .5) & (np.ptp(c, 1) > .03) & (c.min(1) < .8); gain = np.median(t[skin], 0) / np.median(c[skin], 0); print('살색 보정 배율', gain.round(2), '앞그림 색을 받은 점', round(float(good.mean()), 3))
base = (c * gain).clip(0, 1); tone = np.median(t[good & (t.min(1) > .5) & (s < .97)], 0) if (good & (s < .97)).sum() > 500 else np.median(t[skin], 0); lum = base.mean(1, keepdims=True) / np.median(base[skin].mean(1)); isk = (np.ptp(c, 1) > .03) & (c[:, 0] > .25); rng = np.random.default_rng(1); sk = np.where(skin & (t.min(1) > .35))[0]; sk = rng.choice(sk, 2500); kk = np.where(isk & ~good)[0]; X, Y = v[sk].astype('f4'), t[sk].astype('f4')
for z in range(0, len(kk), 20000):  # 안 보이는 살: 보이는 살색을 부드럽게 퍼뜨린다
    e = kk[z:z + 20000]; d2 = ((v[e] ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * v[e] @ X.T).clip(0); wt = np.exp(-d2 / (2 * .06 ** 2)); fl = (wt @ Y + .5 * tone) / (wt.sum(1, keepdims=True) + .5); base[e] = fl * lum[e].clip(.75, 1.05) ** .35
T = cKDTree(v[good]); d, j = T.query(v[~good], workers=-1); near = np.exp(-(d / .012) ** 2)[:, None] * ~cz[~good][:, None]; col = t[good][j]; q = base.copy(); q[~good] = base[~good] * (1 - near) + col * near
bad = np.where(~good)[0][(c[~good].min(1) > .6) & (d < .05)]; dd, jj = T.query(v[bad], workers=-1); q[bad] = t[good][jj]  # 하얗게 빈 속눈썹은 가까운 앞쪽 색
q = q * (1 - s[:, None]) + t * s[:, None]
Z = json.load(open('part/head/feat.json')).get('zmap')
if Z:  # 눈 아래 길이를 원화 비율(눈동자 사이=1)에 맞춘다. 위는 그대로, 턱 아래는 통째로 올린다
    from scipy.interpolate import PchipInterpolator as PI
    z0 = (512 + p[3] - Z['eye']) / p[1]; un = Z['unit'] / p[1]; X0, Y0 = np.array(Z['pts']).T; q0 = (z0 - v2[:, 2]) / un; g = PI(np.r_[-1, X0, X0[-1] + .5, X0[-1] + 9], np.r_[-1, Y0, Y0[-1] + .5, Y0[-1] + 9]); v2[:, 2] = z0 - g(q0) * un
V = np.c_[v2[:, 0], v2[:, 2], -v2[:, 1]].astype('<f4'); C = np.c_[q, np.ones(len(q))].clip(0, 1).astype('<f4'); I = f.astype('<u4'); b = V.tobytes() + C.tobytes() + I.tobytes(); o1, o2 = V.nbytes, V.nbytes + C.nbytes
G = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)], meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, COLOR_0=1), indices=2, material=0)])], materials=[dict(doubleSided=True, pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.6))], buffers=[dict(byteLength=len(b))],
         bufferViews=[dict(buffer=0, byteOffset=0, byteLength=o1), dict(buffer=0, byteOffset=o1, byteLength=C.nbytes), dict(buffer=0, byteOffset=o2, byteLength=I.nbytes)],
         accessors=[dict(bufferView=0, componentType=5126, count=len(V), type='VEC3', min=V.min(0).tolist(), max=V.max(0).tolist()), dict(bufferView=1, componentType=5126, count=len(C), type='VEC4'), dict(bufferView=2, componentType=5125, count=I.size, type='SCALAR')])
j = json.dumps(G).encode(); j += b' ' * (-len(j) % 4); open(out, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(b)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(b), b'BIN\0') + b); print(out, len(v), len(f))
