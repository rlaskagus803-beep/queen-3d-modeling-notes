"""구운 그림의 빈 곳을 가장 가까운 색으로 모두 채운다(멀리서 이음선이 비치지 않게). 결과: work/v3/t_*.png"""
import sys, numpy as np, scipy.ndimage as N; from PIL import Image
for a in sys.argv[1:]:
    x = np.load(f'work/v3/{a}.npy'); m = x[..., 3] > 250; m = m if m.any() else x[..., 3] > 0; i = N.distance_transform_edt(~m, return_distances=False, return_indices=True); Image.fromarray(x[..., :3][i[0], i[1]]).save(f'work/v3/t_{a}.png'); print(a, m.mean().round(2))
