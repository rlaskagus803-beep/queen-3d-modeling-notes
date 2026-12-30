from pathlib import Path
src=(Path(__file__).resolve().parents[2]/'Queen_150k_L/src_L/releaseL.py').read_text(encoding='utf-8-sig')
exec(src[:src.index('for k in [')].replace('textures_L','textures_M'))
import bmesh
bpy.context.preferences.filepaths.save_version=0
bpy.context.scene.collection.objects.unlink(O['Satin'])
for k in ['curl_1','curl_-1']:
 m=O[k].data;p=profile(m);x,y,h=p.T
 t=.115*ramp((h-155)/100);dy=y.copy()+55;dh=h.copy()-185
 y[:]=-55+dy*np.cos(t)+dh*np.sin(t)
 h[:]=185+dh*np.cos(t)-dy*np.sin(t)
 apply(m,p)
m=O['Boot shaft and tread'].data
bm=bmesh.new();bm.from_mesh(m)
bmesh.ops.delete(bm,geom=[v for v in bm.verts if v.co.z<15*u],context='VERTS')
uvl=bm.loops.layers.uv.active
for cx,cy,rx,ry in [(460,-131,32,34),(460,-35,23,22)]:
 grid={}
 for i in range(13):
  for j in range(13):
   a,b=i/6-1,j/6-1
   x=cx+rx*a*np.sqrt(1-b*b/2);y=cy+ry*b*np.sqrt(1-a*a/2)
   grid[i,j]=bm.verts.new(((x-414.6)*u,y*u,(1.4+3*ramp((max(abs(a),abs(b))-.83)/.17))*u))
   if i*j:
    f=bm.faces.new([grid[i-1,j-1],grid[i-1,j],grid[i,j],grid[i,j-1]])
    for l in f.loops:l[uvl].uv=(.014,.014)
bm.to_mesh(m);bm.free();m.update()
m=O['Continuous throat'].data;p=profile(m);x,y,h=p.T
w=ramp((h-225)/5)
for i in range(3):
 e=np.array([e.vertices[:] for e in m.edges]);a,b=np.vstack([e,e[:,::-1]]).T
 q=np.zeros_like(p);np.add.at(q,a,p[b]);q/=np.maximum(1,np.bincount(a,minlength=len(p)))[:,None]
 p[:]=mix(p,q,.28*w*(h<231))
apply(m,p);smooth(m,p,w)
for k in ['skirt','upper','coat','head']:
 m=O[k].data;p=profile(m);x,y,h=p.T;d=abs(x-414.6)
 if k=='skirt':
  w=ramp((-y-48)/24)*ramp((530-h)/31)*ramp((59-d)/20)
  y[:]+=w*(-90-.29*(h-460)+.003*d*d-1.4*np.cos((x-414)*.45)-y)
  apply(m,p);smooth(m,p,w)
 if k=='head':smooth(m,p,ramp((-y-36)/20)*ramp((h-155)/12)*.72)
 a=read(k);W=a.shape[1];uv=np.array([v.uv[:] for v in m.uv_layers.active.data])*W-.5
 if k=='head':
  orig=a[:,:,:3].copy();acc=orig.copy();wt=np.ones_like(orig[:,:,:1])
  for i,j in [(1,0),(-1,0),(0,1),(0,-1),(2,0),(-2,0),(0,2),(0,-2)]:
   z=np.roll(orig,(i,j),(0,1));v=np.exp(-np.sum((z-orig)**2,2,keepdims=True)/.014);acc+=z*v;wt+=v
  filtered=acc/wt
 if k=='skirt':
  from mathutils.bvhtree import BVHTree
  tris=list(m.loop_triangles);tree=BVHTree.FromPolygons(p,[t.vertices[:] for t in tris],all_triangles=True)
  strip=[]
  for X in np.arange(355,476,.25):
   hit,_,idx,_=tree.ray_cast((X,-300,525),(0,1,0));tr=tris[idx]
   B=np.linalg.solve(np.c_[p[list(tr.vertices)][:,[0,2]],np.ones(3)].T,[X,525,1])
   U,V=np.rint(B@uv[list(tr.loops)]).astype(int);strip.append(a[V,U,:3])
  strip=np.array(strip)
 mask={'head':(h>125)&(y<-20),'upper':(h<320)&(d<60),'coat':(d<175)&(y<0)&(h<720),'skirt':(d<72)&(y<-30)&(h<550)}[k]
 exec('if True:\n'+src[src.index(' for tri in m.loop_triangles:'):src.index("  if k=='upper':\n   depth")]+"""
  if k=='skirt':
   w=ramp((-yy-54)/20)*ramp((526-H)/24)*ramp((53-D)/15)
   val=strip[np.clip(((414.6+(xx-414.6)*(1+.001*(525-H))-355)*4).astype(int),0,len(strip)-1)]
   c=mix(c,val*(.52+.48*ramp((H-460)/26))[:,None],w)
  elif k=='upper':
   dep=H-232-28*np.exp(-D/12)*ramp(-yy/15)
   line=ramp((2.1-dep)/.8)*ramp((dep+.5)/.8)
   line=np.maximum(line,ramp((1.35-abs(xx-414.6-.1*(H-260)))/.8)*ramp((H-258)/2))
   val=mix(np.array([.115,.093,.117]),[.91,.69,.37],line)
   c=mix(c,val,ramp((dep+.2)/.65)*ramp((35-D)/14)*ramp(-yy/16)*ramp((300-H)/10))
  elif k=='coat':
   r=D-23-.205*np.maximum(H-493,0)
   gold=ramp((c[:,0]-c[:,2]-.045)/.09)*ramp((c[:,1]-c[:,2]-.012)/.055)
   w=ramp((-yy-55)/20)*ramp((H-453)/14)*ramp((680-H)/45)*ramp((r-5)/2)*ramp((23-r)/4)
   c=mix(c,np.array([.17,.134,.148])+(.024*np.cos(r*.32))[:,None],w*gold)
  else:
   dx=xx-422;F=ramp((-yy-35)/18)
   c=mix(c,filtered[Y,X],F*ramp((H-155)/11)*ramp((195-H)/9))
   eye=F*ramp((169-H)/10)*ramp((H-129)/10)*ramp((abs(dx)-5)/9)
   c=mix(c,(c-.53)*1.22+.53,eye)
   lip=H-186.4+.021*dx**2
   c=mix(c,[.96,.43,.48],F*.43*np.exp(-(dx/11)**4-(lip/1.75)**2))
   c=mix(c,[.51,.12,.15],F*.8*np.exp(-(dx/11.8)**6-(lip/.39)**2))
  a[Y,X,:3]=c
""")
 save(k,a,'coat_studio' if k=='coat' else k)
srcK=(base/'Queen_150k_K/src_K/release.py').read_text(encoding='utf8')
exec(srcK[srcK.index('def stats'):].replace('Queen K','Queen M'))
