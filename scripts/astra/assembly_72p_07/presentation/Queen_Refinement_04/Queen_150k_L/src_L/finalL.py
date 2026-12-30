from mathutils import Vector
import bpy,numpy as np,hashlib,json,struct,os
from pathlib import Path
pub=Path(__file__).resolve().parents[1];base=pub.parent
O=bpy.data.objects
u=1.7/1216
def ramp(x):
 t=np.clip(x,0,1);return t*t*(3-2*t)
def mix(a,b,w):return a+(b-a)*np.asarray(w)[...,None]
def tex(k):return next(n for n in O[k].active_material.node_tree.nodes if n.type=='TEX_IMAGE')
def save(k,a,name):
 dst=pub/'textures_L'/(name+'.png');assert not dst.exists()
 im=bpy.data.images.new(name+' L',a.shape[1],len(a),alpha=False)
 im.pixels.foreach_set(np.clip(a,0,1).astype('f').ravel());im.update();im.filepath_raw=str(dst);im.file_format='PNG';im.save();im.pack()
 old=tex(k).image
 for mat in bpy.data.materials:
  if mat.node_tree:
   for n in mat.node_tree.nodes:
    if n.type=='TEX_IMAGE' and n.image==old:n.image=im
def read(k):
 im=tex(k).image;w,h=im.size;a=np.empty((h,w,4),'f');im.pixels.foreach_get(a.ravel());return a
def profile(m):return np.array([v.co[:] for v in m.vertices])/[u,u,-u]+[414.6,0,1215]
def apply(m,p):
 m.vertices.foreach_set('co',((p-[414.6,0,1215])*[u,u,-u]).astype('f').ravel());m.update()
def smooth(m,p,w):
 ids=np.array([l.vertex_index for l in m.loops]);n=np.array([l.vector[:] for l in m.corner_normals])
 _,ix=np.unique(p.round(3),axis=0,return_inverse=True);ix=ix.ravel()
 e=np.array([e.vertices[:] for e in m.edges]);i,j=ix[np.vstack([e,e[:,::-1]])].T
 v=np.zeros_like(p);np.add.at(v,ix[ids],n)
 def unit(v):return v/np.maximum(1e-7,np.linalg.norm(v,axis=1,keepdims=True))
 v=unit(v)
 for t in range(4):
  q=np.zeros_like(v);np.add.at(q,i,v[j]);v=unit(v+unit(q))
 m.normals_split_custom_set(unit(mix(n,v[ix[ids]],w[ids])))
for k in ['boot','boot | reflected','Boot shaft and tread','Boot shaft and tread | reflected','curl_1','curl_-1','skirt','Continuous throat','upper','coat','head']:
 m=O[k].data
 if m.get('L'):continue
 m['L']=True;p=profile(m);x,y,h=p.T;d=abs(x-414.6)
 if 'boot' in k.lower():
  w=ramp((h-1196)/12);h[:]+=w*(1213-h);apply(m,p);smooth(m,p,w);continue
 if k.startswith('curl'):
  w=ramp((h-160)/115);y[:]+=10*w;x[:]-=np.sign(x-420)*4*w;apply(m,p)
  if k=='curl_1':
   a=read(k);c=a[:,:,:3]
   for step in [2,4,8,16,24,32]:
    c[:]=.5*c+.25*(np.roll(c,step,0)+np.roll(c,-step,0))
   c[:]=c*[.99,1.03,1.04]+.015;save(k,a,'rolled')
  continue
 if k=='skirt':
  w=ramp((h-454)/14)*ramp((514-h)/12)*ramp((47-d)/15)*ramp((-y-55)/20)
  y[:]+=12*w;apply(m,p);smooth(m,p,w);continue
 if k=='Continuous throat':
  import bmesh
  bm=bmesh.new();bm.from_mesh(m)
  ring=[e for e in bm.edges if e.is_boundary and all(abs(1215-v.co.z/u-230.17)<.1 for v in e.verts)]
  print('neck edges',len(ring))
  for v in bmesh.ops.extrude_edge_only(bm,edges=ring)['geom']:
   if isinstance(v,bmesh.types.BMVert):
    v.co.z-=.0015;v.co.y*=.96;v.co.x+=(5*u-v.co.x)*.04
  bm.to_mesh(m);bm.free();m.update()
  a=read(k);c=a[:,:,:3];c[:]=.48*c+.52*np.array([.94,.625,.64])
  for f in m.polygons:
   if f.index>=len(a)**2//256:break
   uv0=np.array(m.uv_layers.active.data[f.loop_start].uv[:])*len(a)
   X,Y=(uv0//16).astype(int)*16
   if X+Y==0 and f.index>0:continue
   if len(f.vertices)!=3:continue
   J,I=np.mgrid[:16,:16];b=np.maximum(0,(I-3)/9);d0=np.maximum(0,(J-3)/9)
   W=np.stack([np.maximum(0,1-b-d0),b,d0],2);W/=W.sum(2,keepdims=True)
   Z=W@h[list(f.vertices)]
   tile=c[Y:Y+16,X:X+16]
   tile[:]=mix(tile,[.937,.606,.631],ramp((Z-218)/11))
  save(k,a,'throat');continue
 if k=='upper':
  w=ramp((h-230.2)/7)*ramp((262-h)/14)
  y[:]+=w*ramp(-y/14)*(-28+0.013*d*d-y)*.55;apply(m,p);smooth(m,p,w)
  next(n for n in O[k].active_material.node_tree.nodes if n.type=='BSDF_PRINCIPLED').inputs['Roughness'].default_value=.58
 if k=='coat':
  edge=lambda h:23+.1025*(h-493+np.sqrt((h-493)**2+144))
  w=ramp((-y-62)/25)*ramp((h-454)/20)*ramp((660-h)/60)*ramp((edge(h)+8-d)/7)
  x[:]+=np.sign(x-414.6)*w*(edge(h)-d)*.87
  b=ramp(y/45)*ramp((23-d)/17)*ramp((h-485)/65)*ramp((1120-h)/20)
  for H in range(490,1120,4):
   sel=(abs(h-H)<16)&(d<32)&(d>10)&(y>35)
   if sel.any():
    ii=(abs(h-H)<2)&(b>0);y[ii]+=.35*b[ii]*(np.percentile(y[sel],75)-y[ii])
  apply(m,p);smooth(m,p,np.maximum(w,b))
 a=read(k);W=a.shape[1];ids=np.array([l.vertex_index for l in m.loops]);uv=np.array([v.uv[:] for v in m.uv_layers.active.data])*W-.5
 if k=='coat':
  from mathutils.bvhtree import BVHTree
  tris=list(m.loop_triangles)
  tree=BVHTree.FromPolygons(p,[t.vertices[:] for t in tris],all_triangles=True)
  lut=[]
  for sign in [-1,1]:
   rows=[]
   for H in range(430,1151,5):
    colors=[]
    for delta in range(-4,5,2):
     for offset in [9,12,15]:
      hit,_,idx,_=tree.ray_cast((414.6+sign*offset,300,H+delta),(0,-1,0))
      if hit is None or hit.y<0:continue
      tr=tris[idx];P=p[list(tr.vertices)][:,[0,2]]
      weights=np.linalg.solve(np.c_[P,np.ones(3)].T,[hit.x,hit.z,1])
      U,V=np.rint(weights@uv[list(tr.loops)]).astype(int)
      colors.append(a[V,U,:3])
    rows.append(np.median(colors,0) if colors else [.24,.19,.20])
   lut.append(np.array(rows))
 mask={'head':(h>130)&(y<-20),'upper':h<297,'coat':(d<160)&((y>0)&(d<45)|(y<0)&(h<680))}[k]
 for tri in m.loop_triangles:
  v=list(tri.vertices)
  if not mask[v].any():continue
  t=uv[list(tri.loops)];lo=np.maximum(0,np.floor(t.min(0)).astype(int)-2);hi=np.minimum(W,np.ceil(t.max(0)).astype(int)+3)
  Y,X=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
  M=np.c_[t,np.ones(3)]
  if abs(np.linalg.det(M))<.01:continue
  T=np.linalg.inv(M);B=X[...,None]*T[0]+Y[...,None]*T[1]+T[2]
  ok=(B>=-1.35*np.linalg.norm(T[:2],axis=0)).all(2)
  X=X[ok];Y=Y[ok];c=a[Y,X,:3];xx,yy,H=(B[ok]@p[v]).T;D=abs(xx-414.6)
  if k=='upper':
   depth=H-232-28*np.exp(-D/12)*ramp(-yy/15)
   skin=np.array([.937,.606,.631])+((H-230)*.0016)[:,None]
   gold=np.array([.88,.65,.32])+(.105*np.cos((depth-1)*2))[:,None]
   cloth=mix(np.array([.115,.093,.117]),gold,ramp((2.65-depth)/.65))
   cloth=mix(cloth,[.8,.55,.26],ramp((3.3-D)/1.3)*ramp((H-258)/4))
   val=mix(skin,cloth,ramp((depth+.36)/.72))
   c=mix(c,val,ramp((295-H)/12)*ramp((64-D)/19))
   tint=ramp((H-254)/20)*ramp((316-H)/19)*ramp((c[:,0]-.48)/.28)*ramp((D-38)/18)
   c=mix(c,[.99,.716,.708],tint*.68)
  elif k=='coat':
   z=np.clip((H-430)/5,0,143);j=z.astype(int)
   sides=[mix(r[j],r[j+1],z-j) for r in lut]
   c=mix(c,mix(*sides,ramp((xx-402)/25)),ramp((12-D)/7)*ramp(yy/14)*ramp((1115-H)/10))
   r=D-edge(H);val=mix(np.array([.145,.115,.132]),[.93,.73,.43],ramp((5-r)/1.1)*ramp((r+.6)/1.2))
   c=mix(c,val,ramp((-yy-60)/20)*ramp((H-451)/14)*ramp((653-H)/60)*ramp((27-r)/7)*(1-ramp((c[:,0]-c[:,2]-.32)/.22)*ramp((r-12)/4)*ramp((.64-c[:,2])/.25)))
  else:
   F=ramp((-yy-32)/16);dx=xx-422
   lip=np.exp(-(dx/16)**4-((H-185)/7)**4)*F
   keep=ramp((c[:,0]-c[:,1]-.27)/.15)
   c=mix(c,[1,.739,.695],lip*(1-keep)*.80)
   eye=ramp((174-H)/7)*F
   c=mix(c,(c-.49)*1.17+.49,eye*.85)
   c[:,1:]*=1-(.047*np.exp(-((abs(dx)-25)/13)**2-((H-170)/9)**2)*F)[:,None]
  a[Y,X,:3]=c
 save(k,a,'coat_studio' if k=='coat' else k)
N=48;M=14;verts=[];faces=[]
for j in range(M+1):
 t=j/M;H=461+38*t
 for i in range(N+1):
  s=i/N*2-1
  verts.append((s*(32+4*t)*u,(-91-13*t+5*s*s+3*ramp((t-.89)/.11))*u,(1215-H)*u))
  if i*j:
   n=len(verts)-1;faces.append((n-N-2,n-1,n,n-N-1))
m=bpy.data.meshes.new('Satin');m.from_pydata(verts,[],faces);m.update()
o=bpy.data.objects.new('Satin',m);bpy.context.scene.collection.objects.link(o)
mat=O['skirt'].active_material.copy();m.materials.append(mat)
uv=m.uv_layers.new()
for f in m.polygons:
 f.use_smooth=True
 for l in f.loop_indices:
  j,i=divmod(m.loops[l].vertex_index,N+1);uv.data[l].uv=(.01+.98*i/N,.99-.98*j/M)
Y,X=np.mgrid[0:384,0:512];s=(X-256)/250;t=1-Y/384
a=np.ones((384,512,4),'f');fold=np.cos(17*s+.3*t)+.42*np.cos(29*s-.5*t)
a[:,:,:3]=np.array([.72,.155,.212])*((.58+.42*ramp((t-.21)/.36))*(1+(.13+.105*t)*fold-.27*s*s-.12*ramp((t-.83)/.16)))[...,None]
im=bpy.data.images.new('Satin source',2,2)
for n in mat.node_tree.nodes:
 if n.type=='TEX_IMAGE':n.image=im
save('Satin',a,'satin')
srcK=(base/'Queen_150k_K/src_K/release.py').read_text(encoding='utf8')
exec(srcK[srcK.index('def stats'):].replace('Queen K','Queen L'))

