from PIL import Image
from pathlib import Path
import sys,json
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/trial_64p_05')
for view in sys.argv[1:]:
    assert view in ('front','left','back')
    pic=Image.open(root/'flow'/('rb'+view+'.png')).convert('RGB')
    assert pic.width*3==pic.height*2
    pic=pic.resize((1024,1536),Image.Resampling.LANCZOS)
    x=302 if view=='left' else 262
    pic=pic.crop((x,300,x+500,800)).resize((1024,1024),Image.Resampling.LANCZOS)
    with (root/'ref'/('crop64-'+view+'.png')).open('xb') as fp:pic.save(fp,'PNG')
