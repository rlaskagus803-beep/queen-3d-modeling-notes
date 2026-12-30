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
def save_glb(path,v,f,c):
    assert np.isfinite(v).all() and np.isfinite(c).all() and f.min()>=0 and f.max()<len(v) and len(v)==len(c)
    x=v[:,[0,2,1]].copy()/cfg['unit']; x[:,2]*=-1
    arrays=[np.ascontiguousarray(x,dtype='<f4'),np.ascontiguousarray(f,dtype='<u4').ravel(),np.ascontiguousarray(c,dtype='<f4')]
    data=b''.join(a.tobytes() for a in arrays)
    d={'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0}],'buffers':[{'byteLength':len(data)}],'bufferViews':[],'accessors':[],'meshes':[{'primitives':[{'attributes':{'POSITION':0,'COLOR_0':2},'indices':1,'mode':4}]}]}
    pos=0
    for i,a in enumerate(arrays):
        d['bufferViews'].append({'buffer':0,'byteOffset':pos,'byteLength':a.nbytes,'target':34963 if i==1 else 34962})
        d['accessors'].append({'bufferView':i,'componentType':5125 if i==1 else 5126,'count':len(a),'type':'SCALAR' if i==1 else 'VEC3'})
        if i==0:d['accessors'][0].update(min=a.min(0).tolist(),max=a.max(0).tolist())
        pos+=a.nbytes
    j=json.dumps(d,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
    with path.open('xb') as out:
        out.write(struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(data),len(j),b'JSON'))
        out.write(j);out.write(struct.pack('<I4s',len(data),b'BIN\0'));out.write(data)
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
v,f,c=read_glb(root/'shell'/'legs_11_solid.glb')
s=np.clip(c,0,1)**(1/2.2)*255
n=len(v)
edges=csr_matrix((np.ones(f.size),(f.ravel(),f[:,[1,2,0]].ravel())),shape=(n,n))
edges=edges.maximum(edges.T)
edges.data[:]=1
edges=edges.multiply(1./np.maximum(np.asarray(edges.sum(1)),1)).tocsr()
params=json.loads((root/'legs_cloth.json').read_text())
# Select black fabric by proximity to median colour measured on each actual material.
tone=np.array(params['samples'])
dark=np.linalg.norm(s-tone[0],axis=1)<np.linalg.norm(s-tone[1],axis=1)
i=np.flatnonzero(dark)
print('Measured black extent',len(i),v[i].min(0),v[i].max(0),flush=True)
cc=connected_components(edges[i][:,i],directed=False)[1]
count=np.bincount(cc)
print('Number of components',len(count),'largest',np.sort(count)[-6:],flush=True)
assert v[i,2].min()>0
print('All black cloth',len(i),v[i].min(0),v[i].max(0),flush=True)
a=v.astype('f8')
for k in range(params['pairs']):
    for rate in params['ab']:a+=rate*(edges@a-a)
pre=a.copy()
local=edges[i,:]
for k in range(params['black_pairs']):
    for rate in params['black_ab']:a[i]+=rate*(local@a-a[i])
assert np.array_equal(a[~dark],pre[~dark])
print('Max displacement',np.linalg.norm(a-pre,axis=1).max(),flush=True)
save_glb(root/'output'/'legs_11_cloth_smoothed.glb',a,f,c)
