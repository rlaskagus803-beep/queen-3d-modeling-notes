"""플로우 시트(앞, 옆, 뒤가 한 장)를 세 장으로 나눠 Pixal3D 입력으로 맞춘다. 인자: 시트이름=부품이름[:h] ...  (:h = 안쪽 빈 구멍도 뚫기, 머리카락처럼 회색이 없는 부품만)
결과: work/in_<부품>_{front,left,back}.png, hi_*, flow/cut/<부품>.png.  오른쪽 아래 별표가 부품에 걸리면 좌우 대칭인 반대쪽 그림으로 메운다."""
import sys, os, numpy as np
from PIL import Image
from scipy import ndimage as N
R = 'D:/ai-tools/queen-local3d-1229/'; H = 1024 / 1.1; os.makedirs(R + 'flow/cut', exist_ok=True)
SX, SY, SR = 2455, None, 58
for a in sys.argv[1:]:
    sh, name = a.split('='); hole = name.endswith(':h'); name = name.replace(':h', ''); im = np.asarray(Image.open(R + f'flow/{sh}.png').convert('RGB')).astype('f4'); h, w = im.shape[:2]
    c = np.median(np.concatenate([im[:40].reshape(-1, 3), im[-40:].reshape(-1, 3)]), 0); s1 = N.gaussian_filter(im, (1.6, 1.6, 0)); d = np.abs(s1 - c).max(2); sat = np.ptp(s1, 2); g = np.abs(N.gaussian_gradient_magnitude(im.mean(2), 1.6)); e0 = d[:40].ravel(); T = max(6.5, np.percentile(e0, 99.7) + 2)
    bg = (d < T) & (sat < 11) & (g < 5); l, k = N.label(N.binary_erosion(bg, iterations=2, border_value=1)); e = set(np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]])) - {0}
    if hole: sz = np.bincount(l.ravel()); e |= {i for i in range(1, k + 1) if sz[i] > 60}
    b = N.binary_dilation(np.isin(l, list(e)), iterations=2, mask=bg); m = ~b; m = N.binary_opening(m, iterations=2); m = N.binary_erosion(m, iterations=1)
    # 별표: 자리가 늘 같다(오른쪽에서 265, 아래에서 272쯤). 회색 바탕 위 밝은 무채색 덩이
    yy, xx = np.mgrid[:h, :w]; st = None
    for cy in (h - 272, h - 254):
        z = (np.abs(xx - 2455) < SR) & (np.abs(yy - cy) < SR)
        st = z if st is None else st | z
    l, k = N.label(m & ~st); sz = np.bincount(l.ravel()); keep = [i for i in range(1, k + 1) if sz[i] > 900]; m0 = np.isin(l, keep); col = m0.any(0); L2, n2 = N.label(N.binary_closing(np.r_[np.zeros(30, bool), col, np.zeros(30, bool)], iterations=8)[30:-30]); sp = sorted([s[0] for s in sorted(N.find_objects(L2), key=lambda s: s[0].start - s[0].stop)[:3]], key=lambda s: s.start)
    x = np.where(m0[:, sp[2]].any(0))[0] + sp[2].start; ax = x[0] + x[-1]; sx = np.where(st.any(0))[0]; mir = ax - sx; ok = (mir >= 0) & (mir < w); near = m0[:, max(0, sx[0] - 8):sx[0]].any() or True
    if ax - 2455 > sp[2].start:
        sub = st[:, sx]; A = im[:, sx].copy(); B = im[:, np.clip(mir, 0, w - 1)]; A[sub] = B[sub]; im[:, sx] = A; M = m0[:, sx].copy(); M2 = m0[:, np.clip(mir, 0, w - 1)]; M[sub] = M2[sub]; m0[:, sx] = M
    m = m0; print(sh, name, '문턱', round(float(T), 1), '칸', [(s.start, s.stop) for s in sp]); S = Image.new('RGB', (3 * 700, 700), (0, 0, 0))
    B = []
    for s in sp: mm = np.zeros_like(m); mm[:, s] = m[:, s]; y, x = np.where(mm); B.append((mm, y.min(), y.max() + 1, x.min(), x.max() + 1))
    h0 = B[0][2] - B[0][1]; k0 = H / max(h0, max(q[4] - q[3] for q in B))
    for i, (v, (mm, y0, y1, x0, x1)) in enumerate(zip(('front', 'left', 'back'), B)):
        al = N.gaussian_filter(mm.astype('f4'), .8); k_ = k0 * h0 / (y1 - y0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; ch = [Image.fromarray((im[..., j] * al).clip(0, 255), 'F').transform((2048, 2048), Image.AFFINE, (.5 / k_, 0, cx - 512 / k_, 0, .5 / k_, cy - 512 / k_), Image.BICUBIC) for j in range(3)]
        hi = Image.fromarray(np.dstack([np.asarray(q) for q in ch]).clip(0, 255).round().astype('u1')); hi.save(R + f'work/hi_{name}_{v}.png', compress_level=2); q = hi.resize((1024, 1024), Image.BOX); q.save(R + f'work/in_{name}_{v}.png')
        t = np.asarray(q.resize((700, 700))).astype('f4'); S.paste(Image.fromarray((t + np.where(t.max(2, keepdims=True) < 3, 1, 0) * np.array([40, 0, 90])).astype('u1')), (700 * i, 0)); print('  ', v, x1 - x0, y1 - y0, '배율', round(k_, 3))
    S.save(R + f'flow/cut/{name}.png')
