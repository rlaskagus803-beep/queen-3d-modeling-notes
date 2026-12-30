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

canvas=Image.new('RGB',(1600,1200),'#edf1f5')
draw=ImageDraw.Draw(canvas)
header(draw,'6단계 검수   /   한 겹으로 다시 만든 결과','전단계보충 24쪽    ·    모형 길이 1 = 1,000    ·    벽 두께 및 안쪽 이동 5    ·    640 × 640 회색 렌더에서 배경이 비치는 내부 영역을 측정')
for col,(label,prefix) in enumerate([('처음 뽑은 GLB',''),('벽 경계에서 5 이동','vdb_'),('바깥 공기 칸 중심에서 5 이동','air_')]):
    x=40+col*516
    draw.text((x+243,157),label,font=font(22,True),fill='#243d54',anchor='mm')
    for row,(name,tag,txt) in enumerate([('upperv1_11','000','상체 정면   ·   칸 1.8'),('boot_11','below','장화 밑창   ·   칸 1.6')]):
        y=188+row*460
        key=prefix+name+'_00001_'
        file=root/'check'/key/f'grey_{tag}.png'
        draw.rounded_rectangle((x,y,x+488,y+446),radius=14,fill='#ffffff')
        draw.text((x+24,y+13),txt,font=font(18,True),fill='#516678')
        im=Image.open(file).convert('RGBA')
        im=im.crop(im.getbbox())
        if name=='boot_11':im=im.transpose(Image.Transpose.ROTATE_90)
        im.thumbnail((450,350),Image.Resampling.LANCZOS)
        canvas.paste(im,(x+(488-im.width)//2,y+44+(350-im.height)//2),im)
        cnt,area=json.loads((root/'qa'/f'shell_holes_{name}.json').read_text())[key+'/'+tag]
        draw.text((x+244,y+414),f'빈 영역 {cnt:,}개    /    {area:,}픽셀',font=font(20,True),fill='#2c694a' if not cnt else '#96382d',anchor='mm')
draw.text((45,1125),'두 계산은 거리의 시작점을 달리한 진단이다. 부품별 원래 두께와 격자 처리법은 미확인이다. 파손된 결과는 조립에 사용하지 않았다.',font=font(20),fill='#33475d')
with (root/'qa'/'shell_comparison.png').open('xb') as f:canvas.save(f,format='PNG')
