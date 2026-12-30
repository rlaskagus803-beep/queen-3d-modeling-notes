import bpy,numpy as np
for k in ['coat','skirt','upper','Boot shaft and tread']:
 m=bpy.data.objects[k].data;p=np.array([v.co[:] for v in m.vertices])*1216/1.7+[414.6,0,-1215];x,y,z=p.T
 print(k)
 for h in ([460,480,500,520,545,575,610,670,760,900,1050] if k=='coat' else [465,480,490,500,510,520] if k=='skirt' else [230,245,260] if k=='upper' else [1210]):
  q=p[(abs(z+h)<(8 if k=='coat' or h>1000 else 4))&(y<(-60 if h>400 and h<1100 else 0))];q=q[q[:,0]>=414];q=q[np.argsort(q[:,0])]
  print(h,q[:6,:2].round(1).tolist(),q[:,1].min() if len(q) else '')
 if k=='coat':
  for h in [600,800,1000]:
   q=p[(abs(z+h)<20)&(y>0)&(abs(x-415)<14)];print(q.round(1)[:10])
