from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json,sys
from scipy import ndimage as N
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/trial_64p_05')
font=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',18)
views=['000','090','180','270','top','below']
def holes(a):
    h=N.binary_fill_holes(a)&~a
    return [int(N.label(h)[1]),int(h.sum())]
for key in sys.argv[1:]:
    w=280
    board=Image.new('RGB',(w*len(views),3*(w+24)),'#e5edf3')
    pen=ImageDraw.Draw(board)
    metrics={}
    for i,tag in enumerate(views):
        raw=Image.open(root.parent/'check'/(key+'_00001_')/('grey_'+tag+'.png')).convert('RGBA')
        solid=Image.open(root/'check'/(key+'_solid')/('grey_'+tag+'.png')).convert('RGBA')
        a,b=[np.asarray(x)[:,:,3]>127 for x in [raw,solid]]
        err=(N.binary_fill_holes(b)&~b)&a
        rgb=Image.new('RGB',(640,640),'#ffffff');rgb.paste(raw,(0,0),raw)
        c=np.array(rgb)
        c[a&~b]=[224,47,33];c[b&~a]=[28,133,214]
        diff=Image.fromarray(c).convert('RGBA')
        metrics[tag]=dict(iou=round(float((a&b).sum()/(a|b).sum()),6),before=holes(a),after=holes(b),loss_px=int(err.sum()))
        for j,(im,lab) in enumerate(zip([raw,solid,diff],[f'{tag} 원본 {holes(a)}',f'한 겹 {holes(b)}',f'겹침 {metrics[tag]["iou"]:.2%}'])):
            small=im.resize((w,w),Image.Resampling.LANCZOS)
            x=i*w;y=j*(w+24)
            board.paste(small,(x,y+24),small)
            pen.text((x+10,y),lab,font=font,fill='#1a3147')
    print(key,metrics)
    with (root/'qa'/(key+'_six.png')).open('xb') as fp:board.save(fp,'PNG')
    with (root/'qa'/(key+'_six.json')).open('x') as fp:json.dump(metrics,fp,indent=2)
