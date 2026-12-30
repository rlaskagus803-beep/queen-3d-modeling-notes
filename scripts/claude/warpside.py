"""옆그림의 코, 입, 턱 높이를 앞그림에 맞춘다(세로로만 부드럽게 민다)."""
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator as I
a = np.asarray(Image.open('part/head/out_left.png').convert('RGB')).astype('f4'); h = a.shape[0]; k = h / 644
f = I(np.array([0, 6, 195, 302, 340, 400, 491, 603, 644]) * k, np.array([0, 6, 195, 300, 332, 385, 455, 603, 644]) * k)  # 앞그림 높이 -> 옆그림 높이
s = f(np.arange(h)).clip(0, h - 1.001); i = s.astype(int); t = (s - i)[:, None, None]; Image.fromarray((a[i] * (1 - t) + a[i + 1] * t).round().astype('u1')).save('part/head/out_leftw.png')
