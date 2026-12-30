import bpy,numpy as np
from pathlib import Path
bpy.ops.wm.open_mainfile(filepath=str(Path(__file__).resolve().parents[1]/'Queen_NoRose_150k.blend'),load_ui=False)
for k in ['head','Continuous throat','upper','skirt']:
 o=bpy.data.objects[k];m=o.data;nt=o.active_material.node_tree
 i=next(n.image for n in nt.nodes if n.type=='TEX_IMAGE');bs=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED')
 a=np.empty(i.size[0]*i.size[1]*4,'f');i.pixels.foreach_get(a);a=a.reshape(i.size[1],-1,4)
 uv=np.array([v.uv[:] for v in m.uv_layers.active.data]);q=(uv*i.size[:]).astype(int)
 h=np.array([1215-m.vertices[l.vertex_index].co.z*1216/1.7 for l in m.loops])
 print(k,i.colorspace_settings.name,bs.inputs['Emission Strength'].default_value,len([f for f in m.polygons if f.use_smooth]),np.median(a[q[:,1]%len(a),q[:,0]%a.shape[1]][abs(h-{'head':205,'upper':230,'Continuous throat':230,'skirt':470}[k])<6],axis=0))
