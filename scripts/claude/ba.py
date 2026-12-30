"""전후 그림. ba.py 앞판.glb 뒤판.glb 출력.png '제목' 카메라...  (카메라 = 방위,높낮이,x,y,z,크기  단위는 m)"""
import sys, subprocess, json; a = sys.argv[1:]; B = 'C:/Program Files/Blender Foundation/Blender 5.3/blender.exe'; W = 'D:/ai-tools/queen-local3d-1229/work/p/'
from PIL import Image, ImageDraw, ImageFont; F = ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf', 30); K = 640; cams = a[4:]; rows = []
ps = [subprocess.Popen([B, '-b', '--factory-startup', '-noaudio', '-P', 'D:/ai-tools/queen-local3d-1229/scripts/ba_shot.py', '--', f, f'ba{j}'] + cams, stdout=subprocess.DEVNULL) for j, f in enumerate(a[:2])]; assert all(p.wait() == 0 for p in ps)
S = Image.new('RGB', (K * len(cams), (K + 52) * 2), (217, 215, 222)); D = ImageDraw.Draw(S); t = a[3].split('|')
for j in range(2):
    D.text((18, j * (K + 52) + 7), t[j], font=F, fill=(38, 34, 43))
    for i in range(len(cams)): S.paste(Image.open(f'{W}ba{j}_{i}.png').convert('RGB'), (i * K, j * (K + 52) + 52))
S.save(a[2]); print(S.size)
