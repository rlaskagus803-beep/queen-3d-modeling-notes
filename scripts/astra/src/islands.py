import bpy,sys,math,json
from pathlib import Path
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Vector
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')
for name in sys.argv[sys.argv.index('--')+1:]:
    file=Path(name)
    assert file.parent==root/'output'
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(file))
    obj=next(o for o in bpy.context.scene.objects if o.type=='MESH')
    mesh=obj.data
    v=np.empty(len(mesh.vertices)*3,dtype=np.float32)
    mesh.vertices.foreach_get('co',v)
    v=v.reshape((-1,3))
    f=np.empty(len(mesh.polygons)*3,dtype=np.int32)
    mesh.loops.foreach_get('vertex_index',f)
    f=f.reshape((-1,3))
    n=len(v)
    a=np.arange(n,dtype=np.int32)
    while True:
        minima=a[f].min(axis=1)
        nxt=a.copy()
        for i in range(3): np.minimum.at(nxt,a[f[:,i]],minima)
        nxt=nxt[nxt]
        if (a==nxt).all():break
        a=nxt
    labels=a[f[:,0]]
    assert np.all(a[f]==labels[:,None])
    keys,freq=np.unique(labels,return_counts=True)
    ordered=keys[np.argsort(-freq)]
    def tree(key):
        faces=f[labels==key]
        ids,inv=np.unique(faces.flatten(),return_inverse=True)
        return BVHTree.FromPolygons(v[ids].tolist(),inv.reshape(-1,3).tolist(),all_triangles=True),ids
    main,ids=tree(ordered[0])
    results=[]
    for key in ordered[1:]:
        branch,ids=tree(key)
        overlaps=len(main.overlap(branch))
        pts=[Vector(p) for p in v[ids]]
        near=min(main.find_nearest(pt)[3] for pt in pts)
        dir10=[Vector((math.sin(math.radians(a)),-math.cos(math.radians(a)),0)) for a in range(0,360,45)]+[Vector((0,0,1)),Vector((0,0,-1))]
        clear=[sum(main.ray_cast(p,d)[0] is None for p in pts) for d in dir10]
        row={'faces':int((labels==key).sum()),'vertices':len(pts),'main_triangle_intersections':overlaps,'min_vertex_to_main':near,'unobstructed_vertices_by_direction':clear}
        if not overlaps and any(clear):print('QA',file.name,row,flush=True)
        results.append(row)
    with (root/'qa'/(file.stem+'_islands.json')).open('x') as fp:json.dump(results,fp,indent=2)
