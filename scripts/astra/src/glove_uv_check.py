from pathlib import Path
import numpy as np,json,struct,hashlib
from PIL import Image
from scipy import ndimage as nd
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/glove_preparation_04')
report={}
for key in ['glove_42_preserved','glove_42_uv_checked']:
    path=root/'output'/(key+'.glb')
    with path.open('rb') as f:
        magic,ver,size=struct.unpack('<4sII',f.read(12))
        assert size==path.stat().st_size and ver==2
        n,tag=struct.unpack('<I4s',f.read(8))
        d=json.loads(f.read(n))
        nb,t=struct.unpack('<I4s',f.read(8))
        binary=f.read(nb)
    def array(idx):
        a=d['accessors'][idx];b=d['bufferViews'][a['bufferView']]
        dtype={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']]
        count={'VEC2':2,'VEC3':3,'VEC4':4,'SCALAR':1}[a['type']]
        return np.frombuffer(binary,dtype=dtype,count=count*a['count'],offset=b.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,count)
    prim=d['meshes'][0]['primitives'][0]
    f=array(prim['indices']).reshape(-1,3)
    v=array(prim['attributes']['POSITION'])
    col=array(prim['attributes']['COLOR_0'])
    assert np.isfinite(v).all() and np.isfinite(col).all()
    ta,tb,tc=v[f[:,0]].astype('f8'),v[f[:,1]].astype('f8'),v[f[:,2]].astype('f8')
    area=np.linalg.norm(np.cross(tb-ta,tc-ta),axis=1)
    row={'triangles':len(f),'vertices':len(v),'degenerate_3D':int(np.sum(area==0)),'channels':list(prim['attributes'].keys())}
    report[key]=row
    if 'TEXCOORD_0' in prim['attributes']:
        uv=array(prim['attributes']['TEXCOORD_0']).astype('f8')
        assert np.isfinite(uv).all()
        tris=uv[f]
        lo,hi=tris.min(1),tris.max(1)
        va=tris[:,1]-tris[:,0];vb=tris[:,2]-tris[:,0]
        areas=np.abs(va[:,0]*vb[:,1]-va[:,1]*vb[:,0])/2
        edges=tris-np.roll(tris,1,axis=1)
        normals=np.stack([edges[:,:,1],-edges[:,:,0]],axis=2)
        pairs=[]
        eps=np.finfo('f8').eps
        for i in range(len(f)):
            ids=np.flatnonzero(np.all((lo[i]<hi[i+1:])&(hi[i]>lo[i+1:]),axis=1))+i+1
            if not len(ids):continue
            axes=np.concatenate([np.broadcast_to(normals[i],normals[ids].shape),normals[ids]],axis=1)
            p1=np.einsum('abc,dc->abd',axes,tris[i])
            p2=np.einsum('abc,adc->abd',axes,tris[ids])
            overlap=np.minimum(p1.max(2),p2.max(2))-np.maximum(p1.min(2),p2.min(2))
            pairs.extend([[int(i),int(j)] for j in ids[np.all(overlap>eps,axis=1)]])
        row.update(uv_bounds=[uv.min(0).tolist(),uv.max(0).tolist()],uv_zero_area=int(np.sum(areas==0)),uv_area=float(areas.sum()),uv_overlaps=len(pairs),first_pairs=pairs[:8])
    print(key,row)
stats={}
for p in (root/'check'/'glove_42_preserved').glob('grey*.png'):
    a,b=[np.asarray(Image.open(root/'check'/key/p.name))[:,:,3]>127 for key in ('glove_42_preserved','glove_42_uv_checked')]
    stats[p.stem]={'iou':float(np.sum(a&b)/np.sum(a|b)),'pieces':[int(nd.label(x)[1]) for x in [a,b]],'hole_px':[int(np.sum(nd.binary_fill_holes(x)&~x)) for x in [a,b]]}
report['silhouette']=stats
print(stats)
assert len(stats)==10
with (root/'check'/'uv_checked_reimport.json').open('x') as f:json.dump(report,f,indent=2)
