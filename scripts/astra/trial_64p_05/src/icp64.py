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
from scipy.spatial import cKDTree
def read(p):return json.loads(p.read_text(encoding='utf8'))
recipe=read(root/'icp.json')
prep=root.parent/'head_preparation_03'
target=read_glb(prep/'output'/'head_42_smoothed.glb')[0].astype(float)
cal=read(prep/'recipe.json')
meas=read(prep/'check'/'measurements.json')
bounds=np.array(read(root.parent/'ref'/'import.json')['bounds'])*cfg['unit']
mid=bounds.mean(0)
world=(bounds[1]-bounds[0]).max()*cal['scale']/cal['image']
eye=cal['plate']['raw_eyes']
mid[2]+=(cal['image']/2-eye)*world
s=cal['plate']['eyes_chin']/((meas['smoothed_chin']-eye)*world)
target=(target-mid)*s
target+=np.array([cal['plate']['eyes'][0],0,-cal['plate']['eyes'][1]])
print('reference',s,target.min(0),target.max(0))
v,f,c=read_glb(root/'output'/'fringe_42_00001_.glb')
rgb=np.clip(c,0,1)**(1/2.2)
diff=rgb[:,0]-rgb[:,2]
grey=np.flatnonzero((diff<recipe['grey_gap'])&(rgb.max(1)<recipe['grey_max']))
sample=grey[np.linspace(0,len(grey)-1,min(len(grey),recipe['count']),dtype='i4')]
pts=v[sample].astype('f8')
tree=cKDTree(target)
scale=np.array(recipe['init_s'])
shift=np.array([recipe['init_xy'][0],0.,-recipe['init_xy'][1]])
print('grey',len(grey),'initial',scale,shift)
shift[1]=target[:,1].min()-v[grey,1].min()*scale[1]
print('nose alignment',shift[1],v[grey][np.argmin(v[grey,1])],target[np.argmin(target[:,1])])
history=[]
for step in range(recipe['iterations']):
    dist,near=tree.query(pts*scale+shift,workers=4)
    use=np.argsort(dist)[:int(len(dist)*recipe['nearest'])]
    src,dst=pts[use],target[near[use]]
    a=src-src.mean(0);b=dst-dst.mean(0)
    k=(a*b).sum(0)/(a*a).sum(0)
    offset=dst.mean(0)-src.mean(0)*k
    scale+=recipe['step']*(k-scale)
    shift+=recipe['step']*(offset-shift)
    history.append((float(dist[use].mean()),scale.tolist(),shift.tolist()))
print('ICP',history[0],history[-1])
pose=v*scale+shift
def graph(f):
    g=csr_matrix((np.ones(f.size),(f.ravel(),f[:,[1,2,0]].ravel())),shape=(len(v),len(v)))
    g=g.maximum(g.T);g.data[:]=1
    return g
edges=graph(f)
w=edges.multiply(1./np.maximum(np.asarray(edges.sum(1)),1)).tocsr()
p=(diff>recipe['blonde_delta']).astype('f8')
for _ in range(recipe['smooth']):p+=recipe['relax']*(w@p-p)
ff=f[(p[f]>recipe['candidate']).all(1)]
labels=connected_components(graph(ff),directed=False)[1][ff[:,0]]
counts=np.bincount(labels)
ff=ff[counts[labels]>=recipe['limit']]
print('components',np.sort(counts)[-6:],'retained',len(ff))
assert len(ff)>0
def export(ff,suffix):
    ids,faces=np.unique(ff.ravel(),return_inverse=True)
    save_glb(root/'output'/('fringe_42_'+suffix+'.glb'),v[ids],faces.reshape(-1,3),c[ids])
    print(suffix,len(ff),pose[ids].min(0),pose[ids].max(0))
export(ff,'detached')
record={'new_trial_only':True,'source':'fringe_42_00001_.glb','grey':len(grey),'icp':history,'detached_faces':len(ff),'initial_reference_scale':s,'step4':[]}
for z,x in recipe['curls']:
    center=pose[ff].mean(1)
    rem=(-center[:,2]>z)&(np.abs(center[:,0]-recipe['center'])>x)
    ff=ff[~rem]
    record['step4'].append({'removed':int(rem.sum()),'remaining':len(ff)})
export(ff,'curledges_removed')
with (root/'qa'/'fringe_42_icp.json').open('x') as out:json.dump(record,out,indent=2)
