import bpy
from pathlib import Path
root=Path(__file__).resolve().parents[1]
obs=[o for o in bpy.context.scene.objects if o.type=='MESH']
imgs={n.image for o in obs for s in o.material_slots for n in s.material.node_tree.nodes if n.type=='TEX_IMAGE'}
print(len(obs),sum(len(o.data.loop_triangles) for o in obs),len(imgs),[(i.name,i.size[:]) for i in imgs if not i.packed_file])
assert all(i.size[0]>0 for i in imgs)
