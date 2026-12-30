"""조립한 모형의 앞모습(원화와 같은 틀)을 원화와 견주어, 전체를 부드럽게 옮기는 표를 만든다. 인자: 렌더.png 출력.npz [앞 표.npz]"""
import sys, numpy as np; sys.path.insert(0, 'scripts')
from PIL import Image
from scipy import ndimage as N
from flow import match, kfeat, feat
q = np.asarray(Image.open(sys.argv[1]).convert('RGBA')).astype(float) / 255; a = q[..., :3] * q[..., 3:]; m = q[..., 3] > .5; J = np.asarray(Image.open('ref/queen_original.png').convert('RGB')).astype(float) / 255
C = np.asarray(Image.open('work/queen_cut.png').convert('RGBA').resize((832, 1216)))[..., 3] > 127; J = J * C[..., None]; f = None
def hair(im):
    r, g, b = np.moveaxis(im, -1, 0); mx = im.max(2) + 1e-6; return N.gaussian_filter(((mx > .5) & (r - b > .1) & (r - b < .5) & (g / mx > .6)).astype(float), 1)
ID = np.asarray(Image.open(sys.argv[1].replace('_0.png', 'id_0.png')).convert('RGBA')).astype(float)[..., :3] / 255; q3 = ID > .5; cd = q3[..., 0] * 4 + q3[..., 1] * 2 + q3[..., 2]; LAY = dict(hairA=cd == 4, hairB=cd == 2, Bun_L=cd == 5, Bun_R=cd == 3, body=cd == 1); LAY['boot'] = (cd == 1) & (np.abs(np.arange(832)[None] - 415.6) < 92) & (np.arange(1216)[:, None] > 942); yy, xx = np.mgrid[:1216, :832].astype(float); face = np.clip(np.clip(1.6 - np.hypot((xx - 422.6) / 48, (yy - 158) / 62), 0, 1) / .6, 0, 1); OUT = {}; tot = np.zeros((2, 1216, 832))
for nm, L in LAY.items():
    f = None; L = L.astype(float)
    for s, rad, sig, st, sm in (((4, 7, 4., 8, 4), (2, 6, 5., 10, 6)) if nm in ('body', 'boot') else ((4, 7, 6., 8, 10), (2, 6, 9., 10, 18))):
        r = lambda x: np.stack([N.zoom(N.uniform_filter(x[..., i], s), 1 / s, order=1) for i in range(x.shape[2])], -1); A, B, ma, mb, wm = r(a), r(J), r(m[..., None].astype(float))[..., 0] > .5, r(C[..., None].astype(float))[..., 0] > .5, r(L[..., None])[..., 0].clip(0, 1)
        F0, F1 = [np.dstack([kfeat(x, mk, st), feat(x, mk, st)[..., :4] * .5, hair(x)[..., None]]) for x, mk in ((A, ma), (B, mb))]; f = match(F0, F1, rad, sig, .004, None if f is None else np.stack([N.zoom(x, 2, order=1)[:A.shape[0], :A.shape[1]] for x in f]) * 2, wm); w = wm + 1e-3 * N.gaussian_filter(wm, 25) + 1e-9; f = np.stack([N.gaussian_filter(x * w, sm) / N.gaussian_filter(w, sm) for x in f])
    f = np.stack([N.zoom(x, 2, order=1)[:1216, :832] for x in f]) * 2
    if nm == 'body': f = f * (1 - face)
    if nm == 'boot': M_ = np.stack([np.ones_like(xx), (xx - 415) / 100, (yy - 1080) / 100], -1); w_ = L > .5; f = np.stack([M_ @ np.linalg.lstsq(M_[w_], x[w_], rcond=None)[0] for x in f])
    if nm[:3] == 'Bun': f = np.stack([np.full((1216, 832), np.average(x, weights=L + 1e-9)) for x in f]); print('   옮김(아래, 오른쪽)', f[:, 0, 0].round(1))
    OUT[nm] = np.stack([N.gaussian_filter(x, 5) for x in f]); tot += OUT[nm] * L; q_ = np.hypot(*OUT[nm])[L > .5]; print(nm, '옮길 양(원화 px) 평균', q_.mean().round(2), '90%', np.quantile(q_, .9).round(2), '최대', q_.max().round(1))
f = tot
if len(sys.argv) > 3:
    G = np.load(sys.argv[3])
    for k in OUT: g = G[k] if k in G else OUT[k] * 0; OUT[k] = g + np.stack([N.map_coordinates(x, [yy + g[0], xx + g[1]], order=1, mode='nearest') for x in OUT[k]])
np.savez(sys.argv[2], **{k: x.astype('f4') for k, x in OUT.items()}); IoU = (m & C).sum() / (m | C).sum(); print('윤곽 겹침', IoU.round(4)); v = np.hstack([J, a * .5 + J * .5, a]); Image.fromarray((v.clip(0, 1) * 255).astype('u1')).save('work/p/_gw.png')
