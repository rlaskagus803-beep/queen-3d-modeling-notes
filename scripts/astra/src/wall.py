from pathlib import Path
import io,json,struct,sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')
for seed in sys.argv[1:]:
    files=list((root/'output').glob(f'{seed}_*.glb'))
    assert len(files)==1
    src=files[0]
    with src.open('rb') as f:
        magic,version,total=struct.unpack('<4sII',f.read(12))
        assert magic==b'glTF' and version==2 and total==src.stat().st_size
        length,tag=struct.unpack('<I4s',f.read(8));assert tag==b'JSON'
        d=json.loads(f.read(length).decode('utf8'))
        length,tag=struct.unpack('<I4s',f.read(8));assert tag==b'BIN\x00'
        raw=f.read(length)
    def field(i):
        a=d['accessors'][i]
        b=d['bufferViews'][a['bufferView']]
        dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        channels={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        st=b.get('byteStride',channels*dtype.itemsize)
        return np.ndarray((a['count'],channels),dtype=dtype,buffer=raw,offset=b.get('byteOffset',0)+a.get('byteOffset',0),strides=(st,dtype.itemsize))
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree
    out=root/'step6'/seed
    out.mkdir()
    cfg=json.loads((out.parent/'settings.json').read_text(encoding='utf8'))
    part=seed.rsplit('_',1)[0]
    cell=cfg['vox'][part]
    thick=cfg['radius']
    p=d['meshes'][0]['primitives'][0]
    assert d['nodes']==[{'mesh':0}] and len(d['meshes'])==len(d['meshes'][0]['primitives'])==1
    v=field(p['attributes']['POSITION'])[:,[0,2,1]].copy()
    v[:,1]*=-1
    v*=cfg['u']
    colors=field(p['attributes']['COLOR_0']).copy()
    assert len(v)==len(colors)
    lo=np.floor((v.min(0)-thick)/cell).astype(int)-2
    hi=np.ceil((v.max(0)+thick)/cell).astype(int)+2
    shape=tuple(hi-lo+1)
    print(seed,cell,shape,flush=True)
    grid=np.zeros(shape,dtype=np.bool_)
    tree=cKDTree(v)
    yz=np.indices(shape[1:],dtype='i4').reshape(2,-1).T
    pts=np.empty((len(yz),3))
    pts[:,1:]=(yz+lo[1:])*cell
    for i in range(shape[0]):
        pts[:,0]=(lo[0]+i)*cell
        dist=tree.query(pts,distance_upper_bound=thick,workers=3)[0]
        grid[i]=(dist<thick).reshape(shape[1:])
    print('wall',grid.sum(),flush=True)
    inside=nd.binary_fill_holes(grid)
    print('inside',inside.sum(),flush=True)
    with (out/'wall.npz').open('xb') as fp:np.savez_compressed(fp,mask=inside,lo=lo,cell=cell,thick=thick,points=v,colors=colors)
