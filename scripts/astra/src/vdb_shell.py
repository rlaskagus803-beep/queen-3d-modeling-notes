import bpy,sys,json,openvdb as vdb,numpy as np
from pathlib import Path
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')
for name in sys.argv[sys.argv.index('--')+1:]:
    path=Path(name)
    assert path.parent==root/'output' and path.is_file()
    key=path.stem.split('_00001_')[0]
    out=root/'step6'/key
    data=np.load(out/'wall.npz')
    lo=data['lo']
    cell=float(data['cell'])
    thick=float(data['thick'])
    transform=vdb.createLinearTransform(voxelSize=cell)
    g=vdb.FloatGrid(1)
    g.transform=transform
    g.copyFromArray(np.where(data['mask'],np.float32(-1),np.float32(1)),ijk=tuple(int(v) for v in lo))
    pts,tri,quads=g.convertToPolygons()
    print('wall',key,len(pts),len(tri),len(quads),flush=True)
    del g
    level=vdb.FloatGrid.createLevelSetFromPolygons(pts,tri,quads,transform=transform,halfWidth=float(np.ceil(thick/cell)+1))
    p,t,q=level.convertToPolygons(isovalue=-thick)
    print('shell',key,len(p),len(t),len(q),p.min(0),p.max(0),flush=True)
    assert len(p)>0 and np.isfinite(p).all()
    with (out/'shell.npz').open('xb') as f:np.savez_compressed(f,points=p,tris=t,quads=q)
    del level
