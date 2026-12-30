from pathlib import Path
import sys,json,struct
import numpy as np
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/trial_64p_05')
cfg=json.loads((root/'settings.json').read_text())
def read_glb(src):
    with src.open('rb') as rd:
        magic,ver,size=struct.unpack('<4sII',rd.read(12));assert magic==b'glTF' and ver==2 and size==src.stat().st_size
        n,tag=struct.unpack('<I4s',rd.read(8));assert tag==b'JSON'
        d=json.loads(rd.read(n))
        n,tag=struct.unpack('<I4s',rd.read(8));assert tag==b'BIN\0'
        raw=rd.read(n)
    def field(i):
        a=d['accessors'][i]
        b=d['bufferViews'][a['bufferView']]
        dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        channels={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        st=b.get('byteStride',channels*dtype.itemsize)
        return np.ndarray((a['count'],channels),dtype=dtype,buffer=raw,offset=b.get('byteOffset',0)+a.get('byteOffset',0),strides=(st,dtype.itemsize))
    p=d['meshes'][0]['primitives'][0]
    assert d['nodes']==[{'mesh':0}] and len(d['meshes'])==len(d['meshes'][0]['primitives'])==1
    v=field(p['attributes']['POSITION'])[:,[0,2,1]].copy()
    v[:,1]*=-1;v*=cfg['unit']
    f=field(p['indices']).ravel().reshape(-1,3).astype('i4')
    c=field(p['attributes']['COLOR_0']).copy()
    return v,f,c
def read_old(key):
    return read_glb(root.parent/'output'/(key+'_00001_.glb'))
from PIL import Image,ImageFont,ImageDraw
import json
record=json.loads((root/'qa'/'legs_uv_reimport.json').read_text())
board=Image.new('RGB',(1536,995),'#eaf0f5')
pen=ImageDraw.Draw(board)
def write(x,y,t,s=24,b=0,color='#284358'):
    pen.text((x,y),t,font=ImageFont.truetype('C:/Windows/Fonts/malgun'+('bd' if b else '')+'.ttf',s),fill=color)
write(40,22,'다리   /   다듬기와 UV 검수',34,1)
write(40,80,'한 겹으로 만든 뒤 전체 4회, 검은 천에 260회 추가 다듬기. 4,500면으로 줄이고 UV 17쌍의 겹침을 풀어 다시 저장.',22)
for row,(name,title) in enumerate([('legs_11_cloth_smoothed','다듬은 원본'),('legs_11_uv','UV를 편 저면 수 모형')]):
    rowlabel=title if row==0 else 'UV 적용본'
    y=135+row*366
    pen.rounded_rectangle((34,y,1502,y+350),radius=14,fill='white')
    write(62,y+130,rowlabel,22,1)
    write(62,y+175,'950,128면' if row==0 else '4,500면',22)
    for idx,tag in enumerate(['grey_000','grey_045','grey_below','rgb_000','rgb_180']):
        im=Image.open(root/'check'/name/(tag+'.png')).convert('RGBA')
        im=im.crop(im.getbbox());im.thumbnail((245,312),Image.Resampling.LANCZOS)
        x=213+idx*255
        board.paste(im,(x+(245-im.width)//2,y+(348-im.height)//2),im)
write(42,885,'다시 열어 확인한 10방향 윤곽 겹침은 98.61–99.52%. 퇴화 면, 면적 없는 UV, 겹친 UV는 모두 0개.',22,1)
write(42,930,'아직 정점색 상태로 종아리 뒤에 회색이 남고 무릎과 골반이 각져 보임. 최종 색 굽기와 장화 조립 전 단계.',21)
with (root/'qa'/'legs_review.png').open('xb') as fp:board.save(fp,'PNG')
