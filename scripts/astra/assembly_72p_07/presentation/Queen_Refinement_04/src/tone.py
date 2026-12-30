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

setting=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/assembly_72p_07/presentation/Queen_Refinement_04')
pub=out/'presentation'

from PIL import Image
from scipy import ndimage as N
def fade(v,a,b):
    t=np.clip((v-a)/(b-a),0,1);return t*t*(3-2*t)
def grade(key):
    src=setting/'textures'/(key+'.png') if key in ['head','fringe','backhair'] else pub/'textures'/(key+'_palette.png')
    dst=setting/'textures'/(key+'_studio.png')
    image=np.array(Image.open(src).convert('RGB'))
    for i in range(0,len(image),256):
        c=image[i:i+256].astype('f4')
        r,g,b=c.transpose(2,0,1)
        d=c.max(2)-c.min(2)
        lum=.3*r+.55*g+.15*b
        if key in ['head','upper','legs']:
            skin=fade(r,115,155)*fade(g/np.maximum(r,1),.32,.57)*fade(b/np.maximum(r,1),.33,.57)
            if key=='head':
                skin*=fade(r-b,2,18)
                new=c*np.array([1.074,.908,1.068])+[4,0,6]
            else:
                new=c*np.array([1.03,.838,.926])+[3,4,4]
                if key=='legs':
                    new=.65*new+.35*(np.array([238,161,165])+(lum[:,:,None]-192)*.45)
                else:
                    new=.50*new+.50*(np.array([248,169,176])+(lum[:,:,None]-195)*.58)
            c+=(new-c)*skin[:,:,None]
        if key in ['coat','collar','glove','sleeve','boot','upper','skirt']:
            bright=fade(r,64,144)
            red=fade(r-g,35,92)*fade(r-b,24,75)*fade(g/np.maximum(r,1),.55,.35)*bright
            gold=fade(g-b,25,68)*fade(r,80,168)*fade(g/np.maximum(r,1),.52,.66)
            leather=fade(d,58,26)*fade(lum,166,80)
            c*=1-.29*leather[:,:,None]
            c+=(c*np.array([1.01,.6,.73])-c)*red[:,:,None]
            c+=(c*np.array([1.13,1.03,.78])-c)*gold[:,:,None]
        if key=='backhair':
            c*=np.array([.94,.89,.90])
        image[i:i+256]=np.rint(c).clip(0,255).astype('u1')
    assert not dst.exists()
    Image.fromarray(image).save(dst,compress_level=2)
    print(key,dst.stat().st_size)
for k in sys.argv[1:]:grade(k)
