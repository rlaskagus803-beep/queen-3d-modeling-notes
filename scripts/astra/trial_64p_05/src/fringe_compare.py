from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/trial_64p_05')
names=['fringe_42_00001_','fringe_42_detached','fringe_42_curledges_removed']
board=Image.new('RGB',(1536,1236),'#eef3f7')
pen=ImageDraw.Draw(board)
def put(x,y,t,size=22,bold=False,color='#263e52'):
    pen.text((x,y),t,font=ImageFont.truetype('C:/Windows/Fonts/malgun'+('bd' if bold else '')+'.ttf',size),fill=color)
put(42,24,'앞머리   /   회색 머리통 분리와 컬 절단',34,True)
put(42,82,'보정 민머리로 새로 그린 세 장을 씨앗 42로 생성. 27–28쪽 순서대로 회색 머리통을 맞춘 뒤 점색으로 분리하고, 원화 위치에서 컬을 자름.',20)
for i,n in enumerate(names):
    x=38+i*489
    pen.rounded_rectangle((x,134,x+477,1100),radius=16,fill='white')
    put(x+20,152,['처음 뽑은 모형','3번   회색 머리통 제거','4번   기존 컬 제거'][i],23,True)
    for j,v in enumerate(['rgb_000','grey_090']):
        im=Image.open(root/'check'/n/(v+'.png')).convert('RGBA')
        im.thumbnail((435,435),Image.Resampling.LANCZOS)
        board.paste(im,(x+21,183+j*423),im)
    record=json.loads((root/'qa'/(n+'_geometry.json')).read_text())
    put(x+22,1045,f"{record['faces']:,}면    /    인덱스 기준 {len(record['components'])}개 연결 성분",19)
    if i==2:
        # Measure the detached portions below the main hair in the side alpha mask.
        from scipy import ndimage as nd
        import numpy as np
        mask=np.asarray(im)[:,:,3]>127
        label,count=nd.label(mask)
        area=np.bincount(label.ravel())
        print('side mask components',[(int(k),int(area[k])) for k in area[1:].argsort()[::-1][:10]+1])
        boxes=nd.find_objects(label);main=area[1:].argmax()+1
        for k,box in enumerate(boxes,1):
            if k==main or area[k]<2:continue
            sy,sx=box
            xx=x+21;yy=183+423
            pen.ellipse((xx+sx.start-10,yy+sy.start-10,xx+sx.stop+10,yy+sy.stop+10),outline='#b6372a',width=3)
put(44,1128,'코끝을 맞추고 25,000점으로 50회 정렬. 가까운 75%의 평균 오차가 2.99픽셀에서 0.74픽셀로 줄어듦.',20)
put(44,1170,'컬을 자른 뒤 옆면에 떠 있는 작은 조각이 보임. 절단 후의 추가 삭제와 코드로 만드는 새 컬은 적용하지 않음.',21,True,'#963b2c')
with (root/'qa'/'fringe_comparison.png').open('xb') as out:board.save(out,'PNG')
