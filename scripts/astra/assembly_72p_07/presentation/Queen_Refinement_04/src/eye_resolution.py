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

rev=setting/'surface_B'
patch={'backhair':(3.,7.),'head':(3.,6.),'fringe':(3.,6.)}

from PIL import Image
from scipy import ndimage as N
def chart(f,u,s):
    q=u[f]*s-.5
    chartid=np.full((s,s),-1,dtype='i4')
    coeff=np.zeros((s,s,2),dtype='f4')
    amin=np.ceil(q.min(1)).astype('i4').clip(0,s-1)
    amax=np.floor(q.max(1)).astype('i4').clip(0,s-1)
    for i,(a,b,c) in enumerate(q):
        x0,y0=amin[i]
        x1,y1=amax[i]
        if x1<x0 or y1<y0:continue
        dx,dy=b-a;ex,ey=c-a
        det=dx*ey-dy*ex
        if det==0:continue
        y,x=np.ogrid[y0:y1+1,x0:x1+1]
        s1=((x-a[0])*ey-(y-a[1])*ex)/det
        s2=((y-a[1])*dx-(x-a[0])*dy)/det
        ok=(s1>=0)&(s2>=0)&(s1+s2<=1)
        chartid[y0:y1+1,x0:x1+1][ok]=i
        coeff[y0:y1+1,x0:x1+1,0][ok]=s1[ok]
        coeff[y0:y1+1,x0:x1+1,1][ok]=s2[ok]
    return chartid,coeff

def fade(x,a,b):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)
def work(key):
    n=np.load((rev if key=='head' else pub)/'models'/(key+'.npz'))
    v,f,uv=n['v'],n['f'],n['uv']
    src=np.asarray(Image.open(rev/'textures'/(key+'.png'))).copy()
    a=np.asarray(Image.open(record['art']).convert('RGB')).astype('f4')
    s=len(src)
    ids,co=chart(f,uv,s)
    for top in range(0,s,64):
        ix=ids[top:top+64];mask=ix>=0
        if not mask.any():continue
        tri=f[ix[mask]];b=co[top:top+64][mask]
        coords=np.einsum('ij,ijk->ik',np.c_[1-b.sum(1),b],v[tri]);x,y,z=coords.T;h=-z
        c=src[top:top+64][mask].astype('f4')
        r,g,b=c.T
        if key=='head':
            dx=x-422.6
            u=420.7+.965*dx
            t=(h-147.6)*.985+146.7
            col=np.stack([N.map_coordinates(a[:,:,l],[t,u],order=3,mode='nearest') for l in range(3)],axis=1)
            eye=fade(h,127,137)*fade(h,162,154)*fade(np.abs(dx),49,42)*fade(y,-25,-36)
            lip=fade(np.abs(h-186),9,3)*fade(np.abs(dx),17,11)*fade(y,-30,-45)
            cover=np.maximum(eye,lip)
            darkness=fade(col[:,1],135,55)
            col=(col-120)*1.18+109
            col*=np.array([1.,.96,.95])
            col*=1-.33*darkness[:,None]
            c+=(col-c)*cover[:,None]
            skin=fade(r,125,206)*fade(g,90,142)
            c*=(1-np.array([.015,.035,.052])*skin[:,None])
        else:
            dx=np.abs(x-414.6)
            face=fade(dx,61,79)*fade(h,377,340)*fade(h,239,270)*fade(r,86,143)*fade(g,52,89)
            gold=fade(g-b,5,45)
            shadow=fade(r,242,125)
            rgb=np.array([241,165,167])-(shadow[:,None]*[31,36,36])
            c+=(rgb-c)*(face*np.maximum(gold,.24))[:,None]
            leather=fade(r,99,33)*fade(h,306,268)
            c*=(1-.22*leather[:,None])
        src[top:top+64][mask]=np.clip(c,0,255).astype('u1')
    pad=N.distance_transform_edt(ids<0,return_indices=True,return_distances=False)
    dst=rev/'textures'/(key+'_finish.png');assert not dst.exists()
    Image.fromarray(src[tuple(pad)]).save(dst,compress_level=2);print(key,dst.stat().st_size)
for k in sys.argv[1:]:work(k)
