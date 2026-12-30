import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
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
    assert d['nodes'][0]['mesh']==0 and len(d['meshes'])==len(d['meshes'][0]['primitives'])==1
    v=field(p['attributes']['POSITION'])[:,[0,2,1]].copy()
    v[:,1]*=-1;v*=cfg['unit']
    f=field(p['indices']).ravel().reshape(-1,3).astype('i4')
    c=field(p['attributes']['COLOR_0']).copy()
    typ=d['accessors'][p['attributes']['COLOR_0']]['componentType']
    if typ==5123:c=c.astype('f4')/65535
    if typ==5121:c=c.astype('f4')/255
    return v,f,c[:,:3]
def read_old(key):
    return read_glb(root.parent/'output'/(key+'_00001_.glb'))
work=root/'rose_free_fit_06'
record=json.loads((work/'reference.json').read_text(encoding='utf8'))

out=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/assembly_72p_07')
def read(path):return json.loads(path.read_text(encoding="utf8"))
plan=read(out/'plan.json')

from PIL import Image
from scipy import ndimage as nd
tex=out/'presentation'/'textures'
palettes={
'skin_upper':([[150,78,66],[226,158,150],[250,198,196],[255,221,220],[255,244,242]],.6,.85),
'skin_legs':([[120,62,56],[186,120,114],[228,168,162],[248,206,203],[255,234,231]],.6,.85),
'blonde':([[98,44,14],[158,84,38],[224,156,116],[252,206,180],[255,240,226]],.45,1),
'pink':([[120,34,58],[176,68,98],[238,147,185],[254,208,233],[255,240,250]],.5,.9),
'black':([[6,3,3],[22,14,14],[46,34,35],[96,74,76],[205,188,190]],.5,.8),
'gold':([[52,26,6],[128,78,26],[190,134,56],[236,190,104],[255,240,192]],.4,.9),
'red_skirt':([[34,4,4],[76,11,10],[142,24,27],[190,40,46],[242,130,136]],.35,1),
'red_coat':([[26,6,6],[58,12,12],[116,24,27],[168,42,48],[226,118,124]],.35,1)}
def ramp(x,a,b):
    t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
def run(key):
    p=tex/(key+('_studio' if key=='coat' else '')+'.png')
    im=np.asarray(Image.open(p)).astype('f4')
    red,g,b=im.transpose(2,0,1)
    if key=='legs':
        skin=(red>150)&(g>.6*red)&(red-b>4)
        mix=nd.gaussian_filter(skin.astype('f4'),26)
        patch=nd.binary_dilation((~skin)&(mix>.62),iterations=5)
        n=nd.gaussian_filter(skin.astype('f4'),14)
        color=nd.gaussian_filter(im*skin[:,:,None],(14,14,0))/np.maximum(n[:,:,None],1e-6)
        im[patch]=color[patch]
        print('leg repair',int(patch.sum()))
    outC=im.copy()
    Y=.3*red+.55*g+.15*b
    d=im.max(2)-im.min(2)
    G=g/np.maximum(red,1)
    B=b/np.maximum(red,1)
    skin=ramp(G,.56,.66)*ramp(B,.55,.64)*ramp(red,120,160)*ramp(red-b,6,18)
    def recolor(name,amount):
        pal,dev,k=palettes[name]
        p=amount>.5
        if p.sum()<5:return
        q=np.percentile(Y[p],[1,12,50,88,99.5])
        pal=np.asarray(pal)
        lim=np.clip(Y.astype('i4'),0,255)
        bins=np.bincount(lim[p],minlength=256)
        mask=bins>0
        for i in range(3):
            avg=np.bincount(lim[p],weights=im[:,:,i][p],minlength=256)/np.maximum(bins,1)
            avg=np.interp(np.arange(256),np.arange(256)[mask],avg[mask])
            lut=(np.interp(np.arange(256),q,pal[:,i])-dev*avg).astype('f4')
            val=lut[lim]+dev*im[:,:,i]
            outC[:,:,i]+=(val-outC[:,:,i])*k*amount
    if key=='backhair':
        pink=ramp(b-g,-12,12)
        recolor('blonde',1-pink)
        recolor('pink',pink)
    elif key!='skirt':
        if key in ['legs','upper']:recolor('skin_'+key,skin)
        recolor('black',ramp(d,50,26)*ramp(Y,205,165)*(1-skin))
        if key in ['upper','coat','sleeve','collar']:
            gold=ramp(G,.60,.68)*ramp(d,38,60)*ramp(B,.72,.62)*(G<=.94)*(1-skin)
            if key=='upper':gold*=ramp(nd.gaussian_filter(skin,14),.4,.2)
            recolor('gold',gold)
    if key in ['coat','skirt']:recolor('red_'+key,ramp(G,.42,.32)*ramp(d,34,58))
    path=tex/(key+'_palette.png')
    assert not path.exists()
    Image.fromarray(np.clip(outC,0,255).astype('u1')).save(path,compress_level=2)
    print('graded',key,path.stat().st_size,flush=True)
for k in sys.argv[1:]:run(k)
