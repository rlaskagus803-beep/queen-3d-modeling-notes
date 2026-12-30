from pathlib import Path
src=(Path(__file__).resolve().parents[2]/'Queen_150k_L/src_L/releaseL.py').read_text(encoding='utf-8-sig')
exec(src[:src.index('for k in [')])
for k in ['skirt','Continuous throat','upper']:
 m=O[k].data;p=profile(m);x,y,h=p.T
 ids=np.array([l.vertex_index for l in m.loops])
 n=np.array([l.vector[:] for l in m.corner_normals])
 if k=='skirt':
  w=ramp((575-h)/48)*ramp((-y-44)/26)*ramp((77-abs(x-414))/30)
  target=np.c_[-.065*np.sin((x-414)*.45),-np.ones_like(x),np.full_like(x,.24)]
 else:
  w=ramp((h-213)/12)*ramp((250-h)/15)*ramp((40-abs(x-420))/12)
  target=np.c_[(x-420)/27,y/27,np.full_like(x,.13)]
 for f in m.polygons:
  if w[list(f.vertices)].max()>.1:f.use_smooth=True
 t=target[ids]
 if k=='skirt':
  for f in m.polygons:
   if f.normal.y>0:t[list(f.loop_indices)]*=-1
 q=mix(n,t,w[ids])
 m.normals_split_custom_set(q/np.maximum(1e-6,np.linalg.norm(q,axis=1,keepdims=True)))
srcK=(base/'Queen_150k_K/src_K/release.py').read_text(encoding='utf8')
exec(srcK[srcK.index('def stats'):].replace('Queen K','Queen M'))

