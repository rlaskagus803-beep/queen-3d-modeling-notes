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
import numpy as np 
from PIL import Image 
from scipy import ndimage as N 
from scipy.optimize import minimize 
def project(v, p):                        # 1,024 그림의 가로, 세로 
    d, k, x, y = p; w = d / (d + v[:, 1]) 
    return 512 + x + v[:, 0] * k * w, 512 + y - v[:, 2] * k * w 
def mask(u, w, n=256): 
    m = np.zeros((n, n), bool) 
    a = (np.c_[w, u] * n / 1024).astype(int).clip(0, n - 1) 
    m[a[:, 0], a[:, 1]] = True 
    return N.binary_fill_holes(N.binary_closing(m, iterations=1)) 
def fit(v, img):                          # v 뽑은 모형(길이 1), 돌린 뒤 
    t = np.asarray(Image.open(img).convert('L').resize( 
        (256, 256), Image.BOX)) > 10 
    t = N.binary_fill_holes(t); s = v[::7] 
    D = N.distance_transform_edt(t) - N.distance_transform_edt(~t) 
    d0 = .5 / np.tan(np.radians(10)) + .5 # 시야각 20도, 거리 3.336 
    P = lambda q: (d0, q[0] * 1000, q[1] * 100, q[2] * 100) 
    def cost(q): 
        m = mask(*project(s, P(q))) 
        return (np.abs(D) * (m != t)).sum() / t.sum() * 100 
    best = min((minimize(cost, (k, 0, y), method='Nelder-Mead', 
        options=dict(xatol=1e-4, fatol=1e-4, maxiter=300, 
            initial_simplex=[(k, 0, y), (k * 1.04, 0, y), 
                             (k, .05, y), (k, 0, y + .05)])) 
        for k in (.95, 1.02, 1.1) for y in (-.1, .0, .1)), 
        key=lambda r: r.fun) 
    m = mask(*project(s, P(best.x))) 
    return P(best.x), (m & t).sum() / (m | t).sum()   # 카메라, 겹침

def run(key):
    path=Path(plan['source']['fringe']) if key=='fringe' else (Path(record['pieces']['crown'][1]) if key=='crown' else out/'dense'/(key+'.glb'))
    v=read_glb(path)[0]/cfg['unit']
    inputFolder=(root if key=='fringe' else root.parent)/'input'
    name={'upper':'upperv1','skirt':'fskirtv4','coat':'coatv4','backhair':'backhairv5','glove':'handv4'}.get(key,key)
    res={}
    for label,coords in zip(['front','left','back','right'],[v,v[:,[1,0,2]]*[1,-1,1],v*[-1,-1,1],v[:,[1,0,2]]*[-1,1,1]]):
        if key=='crown' and label!='front': continue
        if label=='right':
            file=out/'fit'/(key+'_right.png')
            assert not file.exists()
            Image.open(inputFolder/(name+'_left.png')).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(file)
        else:file=inputFolder/(name+'_'+label+'.png')
        assert Image.open(file).size==(1024,1024)
        camera,score=fit(coords,file)
        res[label]=dict(file=str(file),camera=camera,score=score)
        print(key,label,round(score,4),flush=True)
    with (out/'fit'/(key+'.json')).open('x',encoding='utf8') as f:json.dump(dict(in_mesh=str(path),data=res),f,ensure_ascii=False,indent=2)
for key in sys.argv[1:]:run(key)
