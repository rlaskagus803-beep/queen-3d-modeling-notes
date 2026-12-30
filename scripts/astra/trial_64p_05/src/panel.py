from pathlib import Path
import json,sys
from PIL import Image,ImageDraw,ImageFont
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/trial_64p_05')
board=Image.new('RGB',(1580,1440),'#f2f6f9')
pen=ImageDraw.Draw(board)
def font(s,b=False):return ImageFont.truetype('C:/Windows/Fonts/malgun'+('bd' if b else '')+'.ttf',s)
def write(x,y,t,s=23,b=False,color='#203e52'):
    pen.text((x,y),t,font=font(s,b),fill=color)
def show(field,xx,yy,w,h):
    im=Image.open(field).convert('RGBA');im=im.crop(im.getbbox());im.thumbnail((w,h),Image.Resampling.LANCZOS)
    board.paste(im,(xx+(w-im.width)//2,yy+(h-im.height)//2),im)
write(48,27,'왕비님   /   6단계 한 겹 복원 검수',36,True)
write(48,86,'같은 부품과 카메라로 640 × 640에서 확인. 겹침은 원시 모형과 복원본의 여섯 방향 실루엣 교집합 ÷ 합집합.',21)
for j,t in enumerate(['원시 모형','이전 계산','64쪽본 적용','판정에 필요한 관찰']):
    write(62+j*377,140,t,23,True)
for row,(nm,tag,label,caption) in enumerate([
 ('boot_11','below','장화 밑창','이전 61개 구멍 → 0개'),
 ('upperv1_11','000','상체 정면','이전 763개 구멍 → 0개'),
 ('coatv4_11','top','코트 윗면','앞섶 사이에 가로막힌 면 제거'),
 ('legs_11','000','다리 정면','원본에 없던 구멍 0개')]):
    y=184+row*292
    pen.rounded_rectangle((38,y,1542,y+276),radius=12,fill='white')
    def src(prefix=''):return root.parent/'check'/(prefix+nm+'_00001_')/('grey_'+tag+'.png')
    show(src(),56,y+8,346,260)
    if row<2:show(src('vdb_'),433,y+8,346,260)
    elif row==2:
        show(root/'check'/'coat_measured_v2'/'grey_top.png',433,y+22,346,215)
        write(492,y+235,'앞막을 자른 직후',19)
    else:write(482,y+127,'이전 계산 없음',20)
    show(root/'check'/(nm+'_solid')/('grey_'+tag+'.png'),810,y+8,346,260)
    data=json.loads((root/'qa'/(nm+'_six.json')).read_text())
    iou=[m['iou'] for m in data.values()]
    h,t=json.loads((root/'settings.json').read_text())['vox'][nm]
    write(1194,y+57,label,26,True)
    write(1194,y+103,caption,20,True,'#246b5d')
    write(1194,y+151,f'칸 {h:g}  /  두께 {t:g}',20)
    write(1194,y+192,f'겹침 {min(iou):.2%} – {max(iou):.2%}',20)
write(52,1364,'상체 옆에는 원래 외곽과 닿았던 틈이 닫히면서 4픽셀짜리 빈 곳이 생김. 이 중 한 픽셀은 원본 살과 겹침.',19)
write(52,1394,'조립 전 중간 단계의 결과. 겹침 수치는 관찰값이며 완성 기준이 아님.',19)
with (root/'qa'/'shell_retest.png').open('xb') as fp:board.save(fp,'PNG')
