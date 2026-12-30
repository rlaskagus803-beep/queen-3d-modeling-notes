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
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage as N
for name in sys.argv[1:]:
    g=root/'output'/(name+'.glb')
    v,f,c=read_glb(g)
    edges=csr_matrix((np.ones(f.size),(f.ravel(),f[:,[1,2,0]].ravel())),shape=(len(v),len(v)))
    _,comp=connected_components(edges,directed=False)
    counts=np.bincount(comp[f[:,0]])
    order=np.argsort(counts)[::-1]
    rec={'name':g.name,'vertices':len(v),'faces':len(f),'components':[]}
    for l in order:
        if not counts[l]:continue
        pts=v[comp==l]
        rec['components'].append(dict(count=int(counts[l]),mins=pts.min(0).tolist(),maxs=pts.max(0).tolist()))
    print(name,'parts',len(rec['components']),'top',counts[order[:8]])
    check=root/'check'/name
    m=270
    board=Image.new('RGB',(m*5,m*3),'#d6dce1')
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    draw=ImageDraw.Draw(board)
    for i,p in enumerate(sorted(check.glob('*.png'))):
        im=Image.open(p).convert('RGBA')
        im=im.resize((m,m),Image.Resampling.LANCZOS)
        x=i%5*m;y=i//5*m
        board.paste(im,(x,y),im)
        draw.text((x+6,y+6),p.stem,font=font,fill='#314352')
    assert i==13
    draw.text((m*4+6,2*m+90),name+'\n'+str(len(f))+' triangles\n'+str(len(rec['components']))+' components',font=font,fill='#223644')
    with (root/'qa'/(name+'_geometry.json')).open('x') as fp:json.dump(rec,fp,indent=2)
    with (root/'qa'/(name+'_reopen.png')).open('xb') as fp:board.save(fp,'PNG')
