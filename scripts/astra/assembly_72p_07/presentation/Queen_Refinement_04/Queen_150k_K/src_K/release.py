from pathlib import Path
import os
os.environ['OPTIX_CACHE_PATH']=str(Path(__file__).resolve().parents[1]/'tmp')
import bpy,numpy as np,hashlib,json,struct
from mathutils import Vector
pub=Path(__file__).resolve().parents[1]
base=pub.parent
pub=pub/'pass3';pub.mkdir()
O=bpy.data.objects
for k in ['Collar braid','Waist overlap']:bpy.data.objects.remove(O[k],do_unlink=True)
def img(k):return next(n for n in O[k].active_material.node_tree.nodes if n.type=='TEX_IMAGE')
g=bpy.data.images.load(str(base/'surface_G/upper.png'));g.pack();img('upper').image=g
def pixels(i):
 w,h=i.size;a=np.empty(w*h*4,'f');i.pixels.foreach_get(a);return a.reshape(h,w,4)
def save(i,a):
 i.pixels.foreach_set(np.clip(a,0,1).astype('f').ravel());i.update();i.pack()
for k in ['head','legs','curl_1']:
 i=img(k).image;a=pixels(i);c=a[:,:,:3]
 if k.startswith('curl'):
  for axis in [0,1]:
   c[:]=.52*c+.48*sum(np.roll(c,d,axis) for d in [-15,-8,-4,4,8,15])/6
  c[:]=c*[.94,1.02,1.04]+[.018,.009,.004]
  next(n for n in O[k].active_material.node_tree.nodes if n.type=='BSDF_PRINCIPLED').inputs['Roughness'].default_value=.56
 else:
  mask=(c[:,:,0]>.19)&(c[:,:,1]>.068)&(c[:,:,0]>c[:,:,2])
  c[mask]=c[mask]*[1.05,1.07,.99]+[.022,.015,.006]
  if k=='head':c[c[:,:,0]<.18]*=.78
 save(i,a)
u=1.7/1216
def pos(m):return np.array([v.co[:] for v in m.vertices])/u+[414.6,0,-1215]
def ramp(t):t=np.clip(t,0,1);return t*t*(3-2*t)
for k in ['skirt','Skirt edge patches','curl_1','curl_-1','coat','backhair','Continuous throat','upper']:
 m=O[k].data;p=pos(m);x,y,z=p.T;h=-z
 edges=np.array([e.vertices[:] for e in m.edges]);i,j=np.vstack([edges,edges[:,::-1]]).T
 def avg(q):
  a=np.zeros_like(q);np.add.at(a,i,q[j]);return a/np.maximum(1,np.bincount(i,minlength=len(a)))[:,None]
 if k in ['skirt','Skirt edge patches']:
  w=ramp((566-h)/65)*ramp((-y-53)/42)*ramp((72-abs(x-415))/39)
  p[:,2]+=41*w;p[:,1]+=18*w
  if k=='skirt':
   tex=img(k).image;a=pixels(tex);uv=np.array([v.uv[:] for v in m.uv_layers.active.data]);q=(uv*tex.size[:]).astype(int)
   shadow=np.zeros(a.shape[:2],'f')
   strength=ramp((492+p[:,2])/24)*ramp((-p[:,1]-53)/35)*ramp((56-abs(x-415))/20)
   np.maximum.at(shadow,(q[:,1]%len(a),q[:,0]%a.shape[1]),strength[[l.vertex_index for l in m.loops]])
   for axis in [0,1]:
    for step in [1,3,8,16,28]:shadow=np.maximum(shadow,np.maximum(np.roll(shadow,step,axis),np.roll(shadow,-step,axis))*.93)
    for step in [1,2,4,8,16]:shadow=(shadow*2+np.roll(shadow,step,axis)+np.roll(shadow,-step,axis))/4
   a[:,:,:3]*=1-.42*shadow[:,:,None];save(tex,a)
 elif k.startswith('curl'):p[:,1]+=4*ramp((h-112)/110)
 else:
  n=np.zeros_like(p);np.add.at(n,[l.vertex_index for l in m.loops],[l.vector[:] for l in m.corner_normals]);n/=np.maximum(1e-8,np.linalg.norm(n,axis=1)[:,None]);orig=n.copy()
  if k=='coat':w=ramp((42-abs(x-415))/36)*ramp(y/45)
  elif k=='upper':w=ramp((275-h)/36)*ramp((h-230)/6)
  elif k=='Continuous throat':w=ramp((h-200)/9)*ramp((230-h)/7)
  else:w=np.ones(len(p))
  if k=='Continuous throat':
   
   w[:]=0
  for _ in range(4):n+=.46*w[:,None]*(avg(n)-n)
  if k in ['upper','Continuous throat']:n=.93*orig+.07*n
  if k=='coat':
   ids=np.array([l.vertex_index for l in m.loops]);origloop=np.array([l.vector[:] for l in m.corner_normals]);mix=(ramp(y/45)*ramp((42-abs(x-415))/36))[ids,None]
   loop=origloop*(1-mix)+mix*n[ids];m.normals_split_custom_set(loop/np.maximum(.00001,np.linalg.norm(loop,axis=1)[:,None]))
  elif k=='backhair':m.normals_split_custom_set_from_vertices(n/np.maximum(.00001,np.linalg.norm(n,axis=1)[:,None]))
 m.vertices.foreach_set('co',((p-[414.6,0,-1215])*u).astype('f').ravel());m.update()
for o in list(bpy.context.scene.objects):
 if o.type!='MESH' or not o.data.color_attributes:continue
 m=o.data;attr=m.color_attributes[0];c=np.array([v.color[:] for v in attr.data]);p=pos(m)
 if o.name.startswith('Boot'):c[:,:3]*=(1+.28*np.cos(p[:,1]/29)*ramp((-p[:,2]-1170)/20))[:,None]
 c[:,:3]=np.maximum(c[:,:3],0)**(1/2.2)
 if o.name.startswith('Continuous'):
  for key in ['head','upper']:
   mesh=O[key].data;other=pos(mesh);tex=img(key).image;rgb=pixels(tex)
   ids=np.array([l.vertex_index for l in mesh.loops]);uv=np.array([v.uv[:] for v in mesh.uv_layers.active.data])
   q=(uv*np.array(tex.size)-.01).astype(int);col=rgb[q[:,1]%len(rgb),q[:,0]%rgb.shape[1],:3]
   pick=abs(other[ids,2]+(230.17 if key=='upper' else 205))<(1 if key=='upper' else 12)
   xyz=other[ids[pick]]
   for idx,pt in enumerate(p):
    dist=np.linalg.norm(xyz-pt,axis=1);d=dist.min()
    w=ramp(1-d/15)
    target=col[pick][dist<d+.15].mean(0)
    c[idx,:3]+=w*(target-c[idx,:3])
  c[:,:3]=.96*c[:,:3]+.04*np.array([.92,.635,.635])
 size=16;cols=int(np.ceil(np.sqrt(len(m.polygons))));N=cols*size
 a=np.ones((N,N,4),'f');uv=m.uv_layers.new(name='RepairUV')
 yy,xx=np.mgrid[:size,:size];b=np.maximum(0,(xx-3)/9);d=np.maximum(0,(yy-3)/9);weights=np.stack([np.maximum(0,1-b-d),b,d],2);weights/=weights.sum(2,keepdims=True)
 for f in m.polygons:
  X=f.index%cols*size;Y=f.index//cols*size
  a[Y:Y+size,X:X+size]=weights@c[list(f.vertices)]
  for l,(r,t) in zip(f.loop_indices,[(3,3),(12,3),(3,12)]):uv.data[l].uv=((X+r+.5)/N,(Y+t+.5)/N)
 m.color_attributes.remove(attr)
 im=bpy.data.images.new(o.name+' UV',N,N,alpha=False);save(im,a)
 mat=o.active_material.copy();o.active_material=mat;nt=mat.node_tree
 bs=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED')
 if o.name.startswith('Continuous'):bs.inputs['Emission Strength'].default_value=.32
 tex=nt.nodes.new('ShaderNodeTexImage');tex.image=im
 for key in ['Base Color','Emission Color']:nt.links.new(tex.outputs[0],bs.inputs[key])
def stats(path):
 obs=[o for o in bpy.context.scene.objects if o.type=='MESH'];ms={slot.material for o in obs for slot in o.material_slots}
 return dict(meshes=len(obs),triangles=sum(len(o.data.loop_triangles) for o in obs),materials=len(ms),images=len({n.image for m in ms for n in m.node_tree.nodes if n.type=='TEX_IMAGE'}),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
bl=pub/'Queen_NoRose_150k.blend';gl=bl.with_suffix('.glb')
assert not bl.exists() and not gl.exists()
bpy.context.scene['description']='Queen K | Static UV repairs'
bpy.ops.wm.save_as_mainfile(filepath=str(bl),compress=True)
info=dict(blend=stats(bl),emission_postpatch_used=False)
bpy.ops.export_scene.gltf(filepath=str(gl),export_format='GLB',export_vertex_color='NONE',export_animations=False)
raw=gl.read_bytes();doc=json.loads(raw[20:20+struct.unpack_from('<I',raw,12)[0]])
info['constant_white']=[m['name'] for m in doc['materials'] if m.get('emissiveFactor')==[1,1,1] and 'emissiveTexture' not in m]
bpy.ops.wm.read_factory_settings(use_empty=True)
assert not bpy.context.scene.objects
bpy.ops.import_scene.gltf(filepath=str(gl))
info['glb']=stats(gl)
(pub/'verification.json').write_text(json.dumps(info,indent=2))
print(info,flush=True)
src=(base/'src/inspect_I.py').read_text(encoding='utf8')
exec(src[src.index("scene=bpy.context.scene",src.index('assert 145000')):src.index("scene_dir=pub/")])
if not any(d.use for d in prefs.devices):scene.cycles.device='CPU'
scene.render.use_persistent_data=True
scene.render.resolution_x=1350;scene.render.resolution_y=1890
for deg in [0,35,90,180]:
 a=radians(deg);cam.location=(4*sin(a),-4*cos(a),.85);cam.rotation_euler=(Vector((0,0,.85))-cam.location).to_track_quat('-Z','Y').to_euler()
 scene.render.filepath=str(pub/('lit_%03d.png'%deg));bpy.ops.render.render(write_still=True)
exec(src[src.index("scene_dir=pub/"):])

