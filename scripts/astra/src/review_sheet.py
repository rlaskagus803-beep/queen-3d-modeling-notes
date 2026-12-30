from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import numpy as np, json
from scipy.ndimage import label,binary_fill_holes
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')
def font(s,bold=False):return ImageFont.truetype('C:/Windows/Fonts/malgun'+('bd' if bold else '')+'.ttf',s)
def stamp(board,img,x,y,w):
    im=Image.open(img).convert("RGBA")
    im.thumbnail((w,w),Image.Resampling.LANCZOS)
    board.paste(im,(x,y),im)
def header(draw,text,sub):
    draw.text((42,20),text,font=font(34,True),fill='#152739')
    draw.text((42,72),sub,font=font(19),fill='#456074')
    draw.line((42,113,1556,113),fill='#b0c0c8',width=2)

import sys
records=json.loads((root/'qa'/'provenance.json').read_text(encoding='utf8'))
head=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전단계보충_01')
available=[(key,item['name']) for key,item in records['parts'].items() if item['status']=='raw_glb' and key!='head_42']
w,h=1700,1340
im=Image.new('RGB',(w,h),'#F1F4F7')
d=ImageDraw.Draw(im)
d.text((46,20),'왕비님   /   Pixal3D 부품 검수',font=font(36,True),fill='#183850')
d.text((46,78),'5단계 GLB를 Blender에서 다시 열어 촬영한 정면과 왼쪽   ·   크기는 부품별로 다름   ·   정리, 조립, 최종 채색 전',font=font(20),fill='#445B70')
for j,(key,title) in enumerate(available):
    x=42+(j%3)*544
    y=134+(j//3)*293
    d.rounded_rectangle((x,y,x+526,y+273),radius=17,fill='#FFFFFF')
    d.text((x+23,y+15),title,font=font(21,True),fill='#15354E')
    d.text((x+502,y+19),'시드 '+key.split('_')[-1],font=font(17),anchor='rt',fill='#546E84')
    for n,tag in enumerate(['000','090']):
        path=root/'check'/(key+'_00001_')/f'rgb_{tag}.png'
        a=Image.open(path).convert('RGBA')
        a=a.crop(a.getbbox())
        a.thumbnail((239,201),Image.Resampling.LANCZOS)
        im.paste(a,(x+15+n*256+(240-a.width)//2,y+56+(201-a.height)//2),a)
d.text((44,1307),'전단계보충 17–24쪽 기준    ·    앞머리는 민머리 시드 42를 밑판으로 사용   ·   다리는 사용자가 지정한 불투명 검은 브리프',font=font(17),fill='#496279')
with (root/'qa'/'parts_inspection.png').open('xb') as f:im.save(f,format='PNG')
