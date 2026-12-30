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
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
v,f,c=read_old('coatv4_11')
z=v[f,2];zs=np.linspace(v[:,2].max()-10,v[:,2].min()+10,18)
board=Image.new('RGB',(1560,2160),'white')
pen=ImageDraw.Draw(board)
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
for idx,h in enumerate(zs):
    x=idx%3*520+260;y=idx//3*360+182
    for a in range(-400,401,100):pen.line((x+a/2,y-160,x+a/2,y+160),'#bac2cb')
    for a in range(-300,301,100):pen.line((x-250,y+a/2,x+250,y+a/2),'#ede2da')
    pen.text((x-252,y-179),'Z='+str(round(h)),font=font,fill='black')
    faces=f[(z.min(1)<h)&(z.max(1)>=h)]
    heights=v[faces,2]
    points=[]
    for i,j in [(0,1),(1,2),(2,0)]:
        sub=faces[(heights[:,i]<h)!=(heights[:,j]<h)]
        p,q=v[sub[:,i]],v[sub[:,j]]
        t=(h-p[:,2])/(q[:,2]-p[:,2])
        a=p+(q-p)*t[:,None]
        points.append(a)
        rgb=(np.clip(c[sub[:,i]]**(1/2.2),0,1)*255).astype(int)
        for (sx,sy,_),color in zip(a,rgb):
            pen.point((x+sx/2,y+sy/2),fill=tuple(color.tolist()))
    pts=np.vstack(points)
    sample=pts[(abs(pts[:,0])<8)]
    print(round(h),'center y',np.unique((sample[:,1]//5).astype(int))*5)
with (root/'qa'/'coat_18_sections.png').open('xb') as fp:board.save(fp,'PNG')
raw,solid=[np.array(Image.open(pp/'grey_090.png'))[:,:,3]>127 for pp in [root.parent/'check'/'upperv1_11_00001_',root/'check'/'upperv1_11_solid']]
a,b=[nd.binary_fill_holes(q)&~q for q in (raw,solid)]
lab,_=nd.label(b)
print('Upper new area',np.argwhere(b&~a))
for idx in np.unique(lab[b&~a]):
    print(idx,int((lab==idx).sum()),int((a&(lab==idx)).sum()))
