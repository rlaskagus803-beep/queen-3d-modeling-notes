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
def roi(a):
    ys,xs=np.where(a)
    return a[ys.min():ys.max()+1,xs.min():xs.max()+1]
def match(a,b):
    a,b=roi(a),roi(b)
    h,w=a.shape
    rr=round(b.shape[1]*h/b.shape[0])
    b=np.asarray(Image.fromarray(b).resize((rr,h),Image.Resampling.NEAREST))
    width=max(w,rr)
    def pad(m):
        left=(width-m.shape[1])//2
        return np.pad(m,((0,0),(left,width-m.shape[1]-left)))
    a,b=pad(a),pad(b)
    return float((a&b).sum()/(a|b).sum())
tags=['000','045','090','135','180','225','270','315','top','below']
labels=['정면','45°','90°','135°','뒤','225°','270°','315°','위','아래']
allstats={}
import sys
for seed in sys.argv[1:]:
    name=seed.rsplit('_',1)[0]
    work=root/'check'/f'{seed}_00001_'
    board=Image.new('RGB',(1600,866),'#f7f9fa')
    draw=ImageDraw.Draw(board)
    header(draw,f'왕비님    /    {seed}', '기본 출력 GLB를 Blender에 다시 불러와 촬영한 회색 표면    ·    45도 간격 8방향과 위아래')
    stats={}
    for i,(tag,key) in enumerate(zip(tags,labels)):
        x,y=31+(i%5)*310,130+(i//5)*365
        path=work/f'grey_{tag}.png'
        stamp(board,path,x,y,300)
        draw.text((x+150,y+310),key,font=font(20,True),fill='#334e64',anchor='mt')
        alpha=np.asarray(Image.open(path))[:,:,3]>127
        stats[tag]={'components_in_silhouette':int(label(alpha)[1])}
        if tag in ['000','090','180','270']:
            ref={'000':'front','090':'left','180':'back','270':'left'}[tag]
            if name=='crown' and tag!='000':continue
            a=np.asarray(Image.open(root/'input'/f'{name}_{ref}.png')).max(axis=2)>10
            if tag=='270':a=a[:,::-1]
            stats[tag]['silhouette_iou']=match(a,alpha)
    allstats[seed]=stats
    print(seed,stats)
    with (root/'qa'/f'grey_{seed}.png').open('xb') as f:board.save(f,format='PNG')
with (root/'qa'/f'view-check_{sys.argv[1]}.json').open('x') as f:json.dump(allstats,f,indent=2)
