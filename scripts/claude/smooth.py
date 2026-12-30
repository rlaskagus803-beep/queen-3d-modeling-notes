"""각진 피부를 편다. 눈, 속눈썹, 눈썹, 입, 귀는 그대로 두고 이마, 볼, 턱, 뒤통수, 목만 민다. 인자: glb 앞그림 각도 출력glb. 특징 자리는 앞그림 1024 좌표(part/head/feat.json)."""
import sys, json, struct, numpy as np, glb
import scipy.sparse as S
from camfit import fit, project
src, img, fov, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]; b = open(src, 'rb').read(); v, f, c, J = glb.load(src); p, _ = fit(v, img, fov); json.dump([float(q) for q in p], open(out[:-4] + '.cam.json', 'w')); u, w = project(v, p, fov); K = json.load(open('part/head/feat.json'))
fr = v[:, 1] < K['front_y']; keep = np.zeros(len(v)); soft = np.zeros(len(v))
for x0, y0, x1, y1, k in K['boxes']:
    d = np.sqrt(np.maximum(np.maximum(x0 - u, u - x1), 0) ** 2 + np.maximum(np.maximum(y0 - w, w - y1), 0) ** 2); g = np.clip(1 - d / 16, 0, 1) * (fr if k != 'ear' else np.clip((v[:, 1] - K['ear_y']) / .02, 0, 1)); g = g * g * (3 - 2 * g)
    if k == 'nose': soft = np.maximum(soft, g)
    else: keep = np.maximum(keep, g)
E = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]; A = S.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(v),) * 2).tocsr(); A = ((A + A.T) > 0).astype('f8'); D = S.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
x = v.copy(); N1, N2 = K['iters'], K['nose_iters']; m = ((1 - keep) * (1 - soft))[:, None]; q = ((1 - keep) * soft)[:, None]
for i in range(N1): x += (D @ x - x) * .5 * (m + (q if i < N2 else 0))
print('민 거리 가운데값', np.median(np.linalg.norm(x - v, axis=1)[keep < .1]).round(4), '최대', np.linalg.norm(x - v, axis=1).max().round(4))
n = struct.unpack('<I', b[12:16])[0]; a = J['accessors'][J['meshes'][0]['primitives'][0]['attributes']['POSITION']]; o = 28 + n + J['bufferViews'][a['bufferView']].get('byteOffset', 0) + a.get('byteOffset', 0); V = np.c_[x[:, 0], x[:, 2], -x[:, 1]].astype('<f4').tobytes(); open(out, 'wb').write(b[:o] + V + b[o + len(V):])
