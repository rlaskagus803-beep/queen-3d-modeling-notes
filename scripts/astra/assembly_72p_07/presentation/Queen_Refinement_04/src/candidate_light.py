import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import sys,json,struct
import numpy as np
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/trial_64p_05')
cfg=json.loads((root/'settings.json').read_text())
def read_glb(src):
    with src.open('rb') as rd:
        magic,ver,size=struct.unpack('<4sII',rd.read(12));assert magic==b'glTF' and ver==2 and size==src.stat().st_size
        n,tag=struct.unpack('<I4s',rd.read(8));assert tag==b'JSON'
        d=json.loads(rd.read(n))
        n,tag=struct.unpack('<I4s',rd.read(8));assert tag==b'BIN\0'
        raw=rd.read(n)
    def field(i):
        a=d['accessors'][i]
        b=d['bufferViews'][a['bufferView']]
        dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        channels={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        st=b.get('byteStride',channels*dtype.itemsize)
        return np.ndarray((a['count'],channels),dtype=dtype,buffer=raw,offset=b.get('byteOffset',0)+a.get('byteOffset',0),strides=(st,dtype.itemsize))
    p=d['meshes'][0]['primitives'][0]
    assert d['nodes'][0]['mesh']==0 and len(d['meshes'])==len(d['meshes'][0]['primitives'])==1
    v=field(p['attributes']['POSITION'])[:,[0,2,1]].copy()
    v[:,1]*=-1;v*=cfg['unit']
    f=field(p['indices']).ravel().reshape(-1,3).astype('i4')
    c=field(p['attributes']['COLOR_0']).copy()
    typ=d['accessors'][p['attributes']['COLOR_0']]['componentType']
    if typ==5123:c=c.astype('f4')/65535
    if typ==5121:c=c.astype('f4')/255
    return v,f,c[:,:3]
def read_old(key):
    return read_glb(root.parent/'output'/(key+'_00001_.glb'))
work=root/'rose_free_fit_06'
record=json.loads((work/'reference.json').read_text(encoding='utf8'))

out=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/assembly_72p_07')
def read(path):return json.loads(path.read_text(encoding="utf8"))
plan=read(out/'plan.json')

setting=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/assembly_72p_07/presentation/Queen_Refinement_04')
pub=out/'presentation'

import bpy,math,mathutils
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from math import pi, sin, cos, radians
pub=out/'presentation'
rev=setting/'surface_B'
scene_dir=setting/sys.argv[-1]
scene_dir.mkdir()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.samples=24
scene.cycles.max_bounces=4
scene.cycles.use_denoising=True
scene.render.resolution_x=1350;scene.render.resolution_y=1890;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA';scene.render.film_transparent=True
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
scene.view_settings.exposure=-.24
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='OPTIX'
prefs.refresh_devices()
for dev in prefs.devices:dev.use=dev.type=='OPTIX'
print('render devices',[(dev.type,dev.name,dev.use) for dev in prefs.devices],flush=True)
scene.cycles.device='GPU'
world=bpy.data.worlds.new('Slate studio');world.use_nodes=True
world.node_tree.nodes.get('Background').inputs[0].default_value=(.43,.48,.65,1)
world.node_tree.nodes.get('Background').inputs[1].default_value=.50
scene.world=world
unit=1.7/1216
origin=np.array([414.6,0,-1215])
def locate(x):return (np.asarray(x)-origin)*unit
model=bpy.data.collections.new('Rose omitted | Fitting and look development')
scene.collection.children.link(model)
roll=bpy.data.collections.new('Portrait studio')
scene.collection.children.link(roll)
def mksurf(key,base=None,tex=None,attr=None,metal=0,rough=.5,glow=.16):
    m=bpy.data.materials.new('Trial '+key);m.use_nodes=True
    tree=m.node_tree
    bs=tree.nodes.get('Principled BSDF')
    bs.inputs['Roughness'].default_value=rough
    bs.inputs['Metallic'].default_value=metal
    if base is not None:
        bs.inputs['Base Color'].default_value=(*base,1)
        bs.inputs['Emission Color'].default_value=(*base,1)
    else:
        if tex:
            node=tree.nodes.new('ShaderNodeTexImage')
            node.image=bpy.data.images.load(str(tex))
            node.image.pack()
            node.interpolation='Linear'
        else:
            node=tree.nodes.new('ShaderNodeVertexColor');node.layer_name=attr
        node.location=(-540,260)
        tree.links.new(node.outputs['Color'],bs.inputs['Base Color'])
        tree.links.new(node.outputs['Color'],bs.inputs['Emission Color'])
    bs.inputs['Emission Strength'].default_value=glow
    return m
def make_mesh(key,v,f,mat=None,uv=None,norm=None,col=None):
    mesh=bpy.data.meshes.new(key)
    v=np.asarray(v);f=np.array(f,'i4')
    mesh.vertices.add(len(v));mesh.vertices.foreach_set('co',np.asarray(locate(v),'f4').ravel())
    mesh.loops.add(f.size);mesh.loops.foreach_set('vertex_index',f.ravel())
    mesh.polygons.add(len(f));mesh.polygons.foreach_set('loop_start',np.arange(len(f),dtype='i4')*3)
    mesh.update(calc_edges=True)
    mesh.polygons.foreach_set('use_smooth',np.ones(len(f),dtype=bool))
    if uv is not None:
        uv=uv.copy();uv[:,1]=1-uv[:,1]
        lyr=mesh.uv_layers.new(name='Atlas')
        lyr.data.foreach_set('uv',np.asarray(uv[f],'f4').ravel())
    if norm is not None:
        mesh.normals_split_custom_set_from_vertices(norm.tolist())
    if col is not None:
        attr=mesh.color_attributes.new('Color','FLOAT_COLOR','POINT')
        attr.data.foreach_set('color',np.c_[col,np.ones(len(col))].astype('f4').ravel())
    if mat:mesh.materials.append(mat)
    ob=bpy.data.objects.new(key,mesh);model.objects.link(ob)
    return ob
def mirror(ob,x):
    twin=ob.copy();model.objects.link(twin);twin.name=ob.name+' | reflected'
    twin.scale.x=-1;twin.location.x=(x-origin[0])*2*unit
    return twin
meshes={};bvh={}
for k,(metal,rough,glow) in {'coat':(.06,.38,.18),'skirt':(.01,.56,.16),'upper':(.02,.50,.22),'legs':(.0,.55,.25),'sleeve':(.08,.36,.19),'collar':(.06,.41,.18),'glove':(.04,.36,.14),'boot':(.06,.35,.17),'backhair':(.02,.49,.26)}.items():
    q=np.load(pub/'models'/(('coat_studio' if k=='coat' else k)+'.npz'))
    if k=='backhair':q=np.load(rev/'models'/'backhair.npz')
    v,f,uv,norm=[q[n] for n in ['v','f','uv','normal']]
    tex=setting/'textures'/(k+'_studio.png')
    if k=='upper':tex=rev/'textures'/'upper_finish.png'
    if k=='backhair':
        tex=rev/'textures'/'backhair_silk.png'
        # Locally soften sink marks only on the external, rear-facing crown.
        x,y,z=v.T
        target=71-((x-420.6)/94)**2*6+(-z-132)*.078
        fix=np.clip(1-((x-380)/24)**2-((-z-119)/40)**2,0,1)
        fix*=np.clip((y-41)/14,0,1)
        y+=np.maximum(target-y,0)*fix
        norm+=fix[:,None]*([-.07,.99,.06]-norm)
        norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-7)
    if k=='upper':
        mix=np.clip((252+v[:,2])/(252-221),0,1)
        v[:,0]+=mix*(422.6+(v[:,0]-414.6)*.69-v[:,0])
        v[:,1]+=mix*(-5.5+(v[:,1]-1)*.61-v[:,1])
        # Hide the upper opening entirely within the jaw, tapering to the actual collar.
        t=np.clip((234+v[:,2])/14,0,1)
        v[:,2]+=t*6.8
        v[:,0]+=t*.12*(422.6-v[:,0])
        v[:,1]-=t*3.6
        norm[t>0]=norm[t>0]*np.array([1.,1.,.62])
        norm[t>0]/=np.maximum(1e-7,np.linalg.norm(norm[t>0],axis=1,keepdims=True))
    mat=mksurf(k,tex=tex,metal=metal,rough=rough+.08,glow=glow)
    ob=make_mesh(k,v,f,mat,uv,norm);meshes[k]=ob
    if k in ['boot','glove','sleeve']:mirror(ob,415)
    if k in ['coat','upper','sleeve']:bvh[k]=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
for k in ['head','fringe','crown']:
    q=np.load((setting if k=='crown' else rev)/'models'/(k+'.npz'))
    v,f,uv,norm=[q[n] for n in ['v','f','uv','normal']]
    tex=(setting if k=='crown' else rev)/'textures'/(k+'.png')
    if k=='head':
        tex=rev/'textures'/'head_finish.png'
        t=np.clip((-v[:,2]-213)/10,0,1)
        v[:,0]+=.16*t*(422.6-v[:,0])
        v[:,1]+=.24*t*(-5.5-v[:,1])
    mat=mksurf(k,tex=tex,metal=.7 if k=='crown' else 0,rough=.32 if k=='crown' else .65,glow=.38 if k=='head' else .24)
    ob=make_mesh(k,v,f,mat,uv,norm);meshes[k]=ob
print('geometry done',len(model.objects),flush=True)
def color(t):return tuple((np.array(t)/255.)**2.2)
gold=mksurf('Brushed gold',base=color([222,156,49]),metal=.72,rough=.27,glow=.15)
pearl=mksurf('Warm pearl',base=color([238,197,199]),metal=.15,rough=.21,glow=.22)
amber=mksurf('Pendant',base=color([236,178,62]),metal=.50,rough=.27,glow=.22)
def ball(key,xyz,r,mat,normal=None,flat=1):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=8,ring_count=6,radius=1,location=locate(xyz).tolist())
    ob=bpy.context.object
    for p in list(ob.users_collection):p.objects.unlink(ob)
    model.objects.link(ob)
    ob.name=key;ob.data.materials.append(mat)
    ob.scale=(r*unit,r*unit,r*flat*unit)
    if normal is not None:ob.rotation_euler=Vector(normal).to_track_quat('Z','Y').to_euler()
    ob.data.polygons.foreach_set('use_smooth',np.ones(len(ob.data.polygons),dtype=bool))
    return ob
for i,(x,h) in enumerate([(378,450),(375,478),(363,507),(351,537),(330,583),(453,450),(453,478),(464,505),(478,538),(491,584)]):
    p,n,idx,dist=bvh['coat'].ray_cast(Vector((x,-300,-h)),Vector((0,1,0)))
    print('button',i,p)
    if p is not None:ball('Coat stud '+str(i+1),p,6.2,gold,n,.55)
for x in [373,467]:
    for h,r in [(186.5,5),(197,5.6)]:ball('Pearl drop',[x,-4,-h],r,pearl)
u=Vector((121,0,-280)).normalized()
side=Vector((-u.z,0,u.x))*cos(radians(38))+Vector((0,-1,0))*sin(radians(38))
for delta in [7,18,29]:
    center=Vector((647,-14,-598))-u*delta
    p,n,idx,dist=bvh['sleeve'].ray_cast(center+side*80,-side)
    if p is not None:
        ob=ball('Cuff stud',p,4.6,gold,n,.6)
        ball('Cuff stud reflected',[830-p.x,p.y,p.z],4.6,gold,[-n.x,n.y,n.z],.6)
p,n,idx,dist=bvh['upper'].ray_cast(Vector((418,-300,-300)),Vector((0,1,0)))
if p is not None:
    x,y,z=p;y-=4
    pt=[[x,y,z+10.2],[x+7.4,y,z],[x,y,z-18.6],[x-7.4,y,z],[x,y-3.4,z],[x,y+3.4,z]]
    tri=[]
    for i in range(4):tri.extend([(4,(i+1)%4,i),(5,i,(i+1)%4)])
    make_mesh('Pendant',pt,tri,amber)
    ball('Pendant centre',[x,y-3.4,z],3,amber)

strandmat=mksurf('Strands',attr='Color',rough=.50,glow=.10)
for k in ('curl_1','curl_-1','updo'):
    arrays=np.load(setting/'models'/(k+'.npz'))
    h=-arrays['v'][:,2]
    c=arrays['c'].copy()
    if k=='updo':
        c=np.power(c,1.16)*np.array([.88,.84,.81])
    else:
        t=np.clip((h-247)/35,0,1)
        c=np.power(c,1.1)*np.stack([.89+.04*t,.74-.08*t,.64+.19*t],1)
    ob=make_mesh(k,arrays['v'],arrays['f'],strandmat,col=c)
    if k=='updo':mirror(ob,420.6)
thread=mksurf('Braided crown',base=color([168,92,64]),metal=.02,rough=.46,glow=.23)
for side in [1,-1]:
    for braid,count in enumerate([19,18]):
        for i,h in enumerate(np.linspace(88,181,count)):
            t=(h-135.5)/47.5
            x=420.6+side*(77+8*braid-9*t*t+1.5*sin(1.7*i))
            y=-7+10*t*t
            ball('Braid', [x,y,-h],5.5,thread)
    for i,a in enumerate(np.linspace(-105,105,21)):
        angle=radians(a)
        x=420.6+side*(65+26*cos(angle))
        y=-16+10*sin(angle)**2
        z=-133+48*sin(angle)
        ball('Pearl strand',[x,y,z],5.85,pearl)
    for x,h,r in [(71,110,5.6),(73,124,5.2)]:
        ball('Pearl',[420.6+side*x,-14,-h],r,pearl)

# Close the narrow line of sight between the two central rear locks with a tapered internal strand.
def underlock():
    pts=[];tri=[];cols=[]
    columns=14;rings=18
    for row in range(rings):
        t=row/(rings-1)
        r=np.sin(np.pi*t)**.7
        h=311+105*t
        x=454+8*t
        y=153+14*r
        for j in range(columns):
            a=2*pi*j/columns
            pts.append([x+(18*r+.18)*cos(a),y+(16*r+.18)*sin(a),-h])
            grade=np.array([163,81,50])*(1-t)+np.array([201,108,125])*t
            cols.append(color(grade*(.95+.1*sin(a))))
            ix=row*columns+j;nx=row*columns+(j+1)%columns
            if row:tri.extend([(ix,nx,nx-columns),(ix,nx-columns,ix-columns)])
    base=(rings-1)*columns
    for i in range(1,columns-1):tri.extend([(0,i,i+1),(base,base+i+1,base+i)])
    make_mesh('Rear inner lock',np.asarray(pts),tri,strandmat,col=np.array(cols))
underlock()
def area(name,xyz,power,width,tone,target=(0,0,1.12)):
    bulb=bpy.data.lights.new(name,'AREA')
    bulb.shape='DISK';bulb.energy=power;bulb.size=width;bulb.color=tone
    ob=bpy.data.objects.new(name,bulb);roll.objects.link(ob)
    ob.location=xyz;ob.rotation_euler=(Vector(target)-ob.location).to_track_quat('-Z','Y').to_euler()
area('Key',(-1.7,-2.4,3.0),105,2.1,(1,.82,.69))
area('Fill',(1.8,-1.8,1.9),64,2.4,(.77,.85,1))
area('Rim',(1.1,1.4,2.25),135,1.5,(1,.67,.55))
area('Hair light',(-.8,.7,2.6),48,1.25,(1,.92,.89),(0,0,1.45))
cam=bpy.data.objects.new('Lookdev camera',bpy.data.cameras.new('Lookdev camera'));roll.objects.link(cam)
scene.camera=cam;cam.data.type='ORTHO';cam.data.ortho_scale=1.835;cam.data.clip_end=1000
def aim(deg):
    ang=radians(deg)
    cam.location=(4*sin(ang),-4*cos(ang),.85)
    cam.rotation_euler=(Vector((0,0,.85))-cam.location).to_track_quat('-Z','Y').to_euler()
aim(0)
scene.render.filepath='//queen_studio.png'
scene['description']='Queen | Seed 42 | Static, lightweight, rose omitted | Original art eye detail'
scene['source']='Generated parts from this trial only. See technical notes alongside the scene.'
for screen in bpy.data.screens:
    for a in screen.areas:
        if a.type=='VIEW_3D':
            space=a.spaces.active
            space.region_3d.view_perspective='CAMERA'
            space.overlay.show_overlays=False
            space.shading.color_type='TEXTURE'
bpy.ops.object.select_all(action='DESELECT')
for ob in model.objects:ob.select_set(True)
bpy.context.view_layer.objects.active=meshes['upper']
blendpath=scene_dir/'Queen_NoRose_150k.blend'
assert not blendpath.exists()
bpy.ops.wm.save_as_mainfile(filepath=str(blendpath),compress=True)
glb=scene_dir/'Queen_NoRose_150k.glb'
assert not glb.exists()
op=bpy.ops.export_scene.gltf(filepath=str(glb),export_format='GLB',use_selection=True,export_texcoords=True,export_normals=True,export_materials='EXPORT',export_vertex_color='MATERIAL',export_cameras=False,export_lights=False,export_animations=False)
assert 'FINISHED' in op
print('packaged',blendpath.stat().st_size,glb.stat().st_size,flush=True)
for v in [180,0,35,90,145,215]:
    aim(v)
    scene.render.filepath=str(scene_dir/('lit_%03d.png'%v))
    bpy.ops.render.render(write_still=True)
    print('lit',v,flush=True)
aim(0)
