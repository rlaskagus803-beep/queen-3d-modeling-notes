from pathlib import Path
from scipy.sparse import csr_matrix
import numpy as np,struct,json,hashlib
from PIL import Image, ImageDraw
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/head_preparation_03')
cfg=json.loads((root/'recipe.json').read_text(encoding='utf8'))
src=Path(cfg['source'])
input_digest=hashlib.sha256(src.read_bytes()).hexdigest()
with src.open('rb') as f:
    magic,ver,total=struct.unpack('<4sII',f.read(12))
    assert (magic,ver,total)==(b'glTF',2,src.stat().st_size)
    n,tag=struct.unpack('<I4s',f.read(8))
    d=json.loads(f.read(n))
    s,tag_b=struct.unpack('<I4s',f.read(8))
    binary=bytearray(f.read(s))
assert d['nodes']==[{'mesh':0}]
def field(idx,typ,w):
    a=d['accessors'][idx]
    b=d['bufferViews'][a['bufferView']]
    assert 'byteStride' not in b or b['byteStride']==w*4
    return np.ndarray((a['count'],w),dtype=typ,buffer=binary,offset=b.get('byteOffset',0)+a.get('byteOffset',0))
v=field(0,'<f4',3)
tri=field(1,'<u4',1).ravel().reshape(-1,3)
initial=v.astype('f8')
mid=(initial.min(0)+initial.max(0))/2
scale=cfg['scale']*np.ptp(initial,axis=0).max()/cfg['image']
x,y,z=((initial-mid)/scale).T
w=cfg['image']
u=w/2+x
v0=w/2-y
depth=w/2-z
poly=cfg['features']
def region(coord,name):
    xx=np.floor(coord).astype('i4')
    yy=np.floor(v0).astype('i4')
    mask=Image.new('1',(w,w))
    ImageDraw.Draw(mask).polygon([tuple(q) for q in poly[name]],fill=1)
    return np.asarray(mask)[yy,xx]
def front(name):
    a=region(u,name)
    if name in ('eye','brow'):a|=region(w-u,name)
    lo,hi=cfg['frontDepth'][name]
    return a&(depth>=lo)&(depth<=hi)
eyes=front('eye')
brows=front('brow')
lip=front('lip')
ears=(region(u,'earFront')|region(w-u,'earFront'))&region(depth,'earSide')
fixed=eyes|brows|lip|ears
nose=front('nose')&~fixed
summary={'input_sha256':input_digest,'vertices':len(v),'triangles':len(tri),'protected':dict(eyes=int(eyes.sum()),brows=int(brows.sum()),lip=int(lip.sum()),ears=int(ears.sum())),'nose':int(nose.sum())}
print(summary,flush=True)
assert all(summary['protected'].values()) and nose.any()
indices=np.concatenate([tri,tri[:,[1,2,0]]],axis=1)
edges=np.stack((tri.ravel(),np.roll(tri,-1,axis=1).ravel()))
A=csr_matrix((np.ones(edges.shape[1],dtype='f8'),edges),shape=(len(v),len(v)))
A=(A+A.T).tocsr()
A.setdiag(0)
A.eliminate_zeros()
A.data[:]=1
deg=np.diff(A.indptr)
A.data[:]=np.repeat(1/np.maximum(1,deg),deg)
movable=~fixed&(deg>0)
p=initial.copy()
for i in range(cfg['passes']):
    if i==cfg['nose_passes']:
        check_nose=p[nose].copy()
        movable[nose]=False
    delta=(A@p-p)*cfg['step']
    delta[~movable]=0
    p+=delta
    if (i+1)%65==0:print('pass',i+1,flush=True)
assert np.isfinite(p).all()
assert (p[fixed]==initial[fixed]).all() and (p[nose]==check_nose).all()
v[:]=p
summary['fixed_max_displacement']=float(np.abs(p[fixed]-initial[fixed]).max())
summary['max_displacement']=float(np.linalg.norm(p-initial,axis=1).max())
summary['rms_displacement']=float(np.sqrt(np.mean(np.sum((p-initial)**2,1))))
summary['degenerate_before_after']=[]
for loc in [initial,v]:
    a,b,c=loc[tri[:,0]],loc[tri[:,1]],loc[tri[:,2]]
    norm=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    summary['degenerate_before_after'].append(int((norm==0).sum()))
d['accessors'][0].update(min=v.min(0).tolist(),max=v.max(0).tolist())
j=json.dumps(d,separators=(',',':'),ensure_ascii=False).encode()
j+=b' '*(-len(j)%4)
target=root/'output'/'head_42_smoothed.glb'
with target.open('xb') as f:
    f.write(struct.pack('<4sII',magic,ver,28+len(j)+len(binary)))
    f.write(struct.pack('<I4s',len(j),tag))
    f.write(j)
    f.write(struct.pack('<I4s',len(binary),tag_b))
    f.write(binary)
assert hashlib.sha256(src.read_bytes()).hexdigest()==input_digest
summary['output_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
summary['output_bounds']=[v.min(0).tolist(),v.max(0).tolist()]
with (root/'check'/'smooth_metrics.json').open('x') as f:json.dump(summary,f,indent=2)
print(summary,flush=True)
