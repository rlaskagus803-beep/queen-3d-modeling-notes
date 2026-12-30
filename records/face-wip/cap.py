import numpy as np
from PIL import Image
from scipy import ndimage as N
d=np.load('/tmp/w/headmesh.npz');v,f,uv=d['v'],d['f'],d['uv']
tex=np.asarray(Image.open('/tmp/w/head.png').convert('RGB')).astype('f4')
S=12;x0,h0,W,H=350,80,146*S,136*S
D=np.full((H,W),1e9);T=np.full((H,W),-1);B=np.zeros((H,W,2),'f4')
P=np.stack([(v[:,0]-x0)*S-.5,(-v[:,2]-h0)*S-.5],1)
for i,t in enumerate(f):
  a,b,c=P[t];lo=np.maximum(np.ceil(np.min([a,b,c],0)).astype(int),0);hi=np.minimum(np.floor(np.max([a,b,c],0)).astype(int),[W-1,H-1])
  if (hi<lo).any():continue
  e,g=b-a,c-a;det=e[0]*g[1]-e[1]*g[0]
  if abs(det)<1e-9:continue
  yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1];dx=xx-a[0];dy=yy-a[1]
  s=(dx*g[1]-dy*g[0])/det;r=(dy*e[0]-dx*e[1])/det;ok=(s>=-1e-6)&(r>=-1e-6)&(s+r<=1+1e-6)
  y=v[t[0],1]*(1-s-r)+v[t[1],1]*s+v[t[2],1]*r
  sl=np.s_[lo[1]:hi[1]+1,lo[0]:hi[0]+1];ok&=y<D[sl]
  D[sl][ok]=y[ok];T[sl][ok]=i;B[sl][ok]=np.stack([s,r],-1)[ok]
m=T>=0;q=uv[T[m]];b=B[m];u=q[:,0]*(1-b.sum(1))[:,None]+q[:,1]*b[:,:1]+q[:,2]*b[:,1:]
C=np.zeros((H,W,3),'f4');C[m]=np.stack([N.map_coordinates(tex[:,:,k],[(1-u[:,1])*2048-.5,u[:,0]*2048-.5],order=1) for k in range(3)],1)
np.savez('/tmp/w/cap.npz',D=D,T=T,C=C)
Image.fromarray(C.clip(0,255).astype('u1')).save('cap.png')
gy,gx=np.gradient(np.where(m,D,np.nan),1/S);n=np.stack([gx,gy,np.ones_like(gx)],-1);n/=np.linalg.norm(n,axis=-1,keepdims=True)
sh=np.nan_to_num(n@np.array([-.5,-.5,.7]));Image.fromarray((sh.clip(0,1)*255).astype('u1')).save('clay.png')
# layers: y extents at eye col
for X,Hh in [(449,146),(396,146),(422,186),(422,120),(449,127)]:
  a=v[f];p=a[:,:,[0,2]].copy();p[:,:,1]*=-1;hits=[]
  for tri,t in zip(p,a):
    e=tri[1]-tri[0];g=tri[2]-tri[0];w=np.array([X,Hh])-tri[0];dt=e[0]*g[1]-e[1]*g[0]
    if abs(dt)<1e-9:continue
    s=(w[0]*g[1]-w[1]*g[0])/dt;r=(e[0]*w[1]-e[1]*w[0])/dt
    if s>=0 and r>=0 and s+r<=1:hits.append(round(float(t[0,1]*(1-s-r)+t[1,1]*s+t[2,1]*r),1))
  print(X,Hh,sorted(hits))
