import bpy,numpy as np
from pathlib import Path
pub=Path(__file__).resolve().parents[1]
for o in bpy.context.scene.objects:
 if o.type!='MESH':continue
 if o.name not in ['head','upper','coat','skirt','Continuous throat','curl_1'] and 'oot' not in o.name:continue
 m=o.data;p=np.array([v.co[:] for v in m.vertices])*1216/1.7+[414.6,0,-1215];p[:,2]*=-1
 im=next(n.image for n in o.active_material.node_tree.nodes if n.type=='TEX_IMAGE')
 uv=np.array([v.uv[:] for v in m.uv_layers.active.data]);ids=np.array([l.vertex_index for l in m.loops])
 print(o.name,len(p),p.min(0),p.max(0),im.name,im.size[:],uv.min(0),uv.max(0))
 if o.name in ['upper','head','coat','skirt','curl_1']:
  im.scale(400,400);im.save(filepath=str(pub/'tmp'/(o.name+'.png')))
  q=p[ids];x,y,h=q.T
  for H in ([236,250,265,280] if o.name=='upper' else [475,490,510] if o.name=='skirt' else [500] if o.name=='coat' else [182]):
   for s in ([-1,1] if o.name=='coat' else [-1]):
    ix=np.where((abs(h-H)<4)&(s*y>0)&(abs(x-415)<85))[0];ix=ix[np.argsort(x[ix])]
    print(H,np.c_[q[ix],uv[ix]*400][::max(1,len(ix)//6)].round(1))
