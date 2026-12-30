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
    result={'file':src.name,'bytes':total,'meshes':[]}
    for mesh in d['meshes']:
        for p in mesh['primitives']:
            assert p.get('mode',4)==4
            v=field(p['attributes']['POSITION'])
            f=field(p['indices']).ravel().reshape(-1,3).astype('i4')
            assert f.min()>=0 and f.max()<len(v) and np.isfinite(v).all()
            e=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
            adjacency=csr_matrix((np.ones(len(e),dtype='u1'),(e[:,0],e[:,1])),shape=(len(v),len(v)))
            n,labels=connected_components(adjacency,directed=False)
            counts=np.bincount(labels[f[:,0]],minlength=n)
            ordered=counts.argsort()[::-1]
            bounds=[]
            for lab in ordered[:12]:
                q=v[labels==lab]
                bounds.append({'triangles':int(counts[lab]),'min':q.min(0).tolist(),'max':q.max(0).tolist()})
            area2=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
            stats={'vertices':len(v),'triangles':len(f),'attributes':list(p['attributes'].keys()),'components_with_faces':int(np.sum(counts>0)),'component_sizes':[int(x) for x in counts[ordered[:24]]],'bounds_largest':bounds,'degenerate_faces':int((area2==0).sum())}
            print(src.name,len(v),len(f),stats['attributes'],stats['components_with_faces'],stats['component_sizes'],stats['degenerate_faces'],flush=True)
            result['meshes'].append(stats)
    with (root/'qa'/f'geometry_{seed}.json').open('x') as f:json.dump(result,f,indent=2)
