from pathlib import Path
import numpy as np,sys
from scipy.spatial import cKDTree
from scipy import ndimage as nd
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')/'step6'
for key in sys.argv[1:]:
    out=root/key
    raw=np.load(out/'wall.npz')
    cell=float(raw['cell'])
    thick=float(raw['thick'])
    inside=raw['mask']
    exterior=nd.binary_dilation(inside)&~inside
    tree=cKDTree(np.argwhere(exterior))
    depth=np.zeros(inside.shape,dtype='f4')
    for i in range(0,len(depth),16):
        ids=np.argwhere(inside[i:i+16])
        ids[:,0]+=i
        depth[tuple(ids.T)]=tree.query(ids,workers=3)[0]*cell
    print(key,'peak',depth.max(),'n',np.count_nonzero(depth>thick),'components',nd.label(depth>thick)[1],flush=True)
    with (out/'depth.npz').open('xb') as f: np.savez_compressed(f,depth=depth)
