import bpy,sys,numpy as np
bpy.ops.wm.open_mainfile(filepath='/tmp/w/J.blend',load_ui=False)
sc=bpy.context.scene
print(sc.render.engine,sc.view_settings.view_transform,sc.view_settings.look,sc.view_settings.exposure)
from collections import Counter
print(Counter(o.name.split(' ')[0].split('.')[0] for o in sc.objects))
for n in ['head','fringe','neck','Continuous throat']:
  o=bpy.data.objects.get(n)
  if o: print(n,len(o.data.vertices),len(o.data.polygons),[m.name for m in o.data.materials],o.matrix_world,o.data.uv_layers.keys())
o=bpy.data.objects['head'];m=o.data
co=np.empty(len(m.vertices)*3);m.vertices.foreach_get('co',co);co=co.reshape(-1,3)
f=np.array([list(p.vertices) for p in m.polygons]);uv=np.empty(len(m.loops)*2);m.uv_layers[0].data.foreach_get('uv',uv)
np.savez('/tmp/w/headmesh.npz',v=co/(1.7/1216)+[414.6,0,-1215],f=f,uv=uv.reshape(-1,3,2))
x=co/(1.7/1216)+[414.6,0,-1215];print(x.min(0),x.max(0))
print([ (nn.type) for nn in m.materials[0].node_tree.nodes],m.materials[0].node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value)
