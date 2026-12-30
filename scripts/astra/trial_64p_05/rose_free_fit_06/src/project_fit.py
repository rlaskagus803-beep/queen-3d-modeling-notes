from pathlib import Path
import sys,json,struct
import numpy as np
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02/trial_64p_05')
cfg=json.loads((root/'settings.json').read_text())
import bpy,math,hashlib
from mathutils import Matrix,Vector
work=root/'rose_free_fit_06'
def read(path):return json.loads(path.read_text(encoding='utf8'))
d=read(work/'reference.json')
extra=read(work/'measurements.json')
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
resolution=(832,1216)
units=cfg['unit']
output=work/'qa'
rawBounds=np.array(read(root.parent/'ref'/'import.json')['bounds'])*units
headRecipe=read(root.parent/'head_preparation_03'/'recipe.json')
icp=read(root/'qa'/'fringe_42_icp.json')['icp'][-1]
def assemble_projection(key,verts,box):
    xa,xb,za,zb,ya,yb=box
    if key in extra['hemMeasured']:xa,xb=extra['hemMeasured'][key]
    lo=verts.min(0);hi=verts.max(0);w=hi-lo;ctr=(hi+lo)*.5
    ratio=np.array([(xb-xa)/w[0],(yb-ya)/w[1],(zb-za)/w[2]])
    center=np.array([d['center'],(ya+yb)*.5,-(za+zb)*.5])
    if key=='backhair':center[0]=d['backhairX']
    if key in ('upper','legs'):ratio[1]=ratio[0]
    if key=='boot':
        b=d['boot']
        ratio[1]=ratio[2]=b['height']/w[2];ratio[0]=ratio[2]*b['xratio']
        center[0]=d['center']+b['offset']
    if key=='glove':
        ratio[:]=ratio[2]
        center[0]=xa+ratio[2]*w[0]/2
    if key=='head':
        shift=rawBounds.mean(0)
        unit=(rawBounds[1]-rawBounds[0]).max()*headRecipe['scale']/headRecipe['image']
        shift[2]+=(headRecipe['image']/2-extra['faceEyeY'])*unit
        ratio[:]=d['chin']/((extra['faceChinY']-extra['faceEyeY'])*unit)
        mat=np.diag(ratio)
        return mat,np.array([d['headX'],0.,-d['eyeY']])-mat@shift
    if key=='fringe':
        return np.diag(icp[1]),np.array(icp[2])
    if key=='sleeve':
        start,end=np.array(extra['sleeveMeasured'])
        target0,target1=np.array(d['arm'])*[1,-1]
        t=(verts[:,2]-start[1])/(end[1]-start[1])
        delta=verts[:,0]-start[0]-t*(end[0]-start[0])
        along=target0[0]+t*(target1[0]-target0[0])
        # The section width is measured from the visible outer limits of the target sleeve.
        low,high=0.,1.
        for _ in range(35):
            scale=(low+high)/2
            if np.ptp(along+scale*delta)>xb-xa:high=scale
            else:low=scale
        wz=(target1-target0)/(end[1]-start[1])
        wz[0]-=scale*(end[0]-start[0])/(end[1]-start[1])
        mat=np.array([[scale,0,wz[0]],[0,scale,0],[0,0,wz[1]]])
        return mat,np.array([target0[0],center[1],target0[1]])-mat@np.array([start[0],ctr[1],start[1]])
    if key=='crown':
        angle=math.radians(-d['crown']['tilt'])
        cs,sn=math.cos(angle),math.sin(angle)
        ratio[1]=ratio[0]*d['crown']['depthRatio']
        mat=np.array([[1.,0,0],[0,cs,-sn],[0,sn,cs]])@np.diag(ratio)
        depth=verts@mat.T
        mat[2]*=(zb-za)/np.ptp(depth[:,2])
        depth=verts@mat.T
        return mat,center-(depth.min(0)+depth.max(0))*.5
    mat=np.diag(ratio)
    return mat,center-mat@ctr
stats={}
objects=[]
for index,(key,(name,path,box)) in enumerate(d['pieces'].items()):
    p=Path(path)
    assert p.suffix=='.glb' and p.is_relative_to(root.parent)
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.import_scene.gltf(filepath=path)
    imported=[ob for ob in bpy.context.selected_objects if ob.type=='MESH']
    assert len(imported)==1
    ob=imported[0];ob.name=key
    initial=ob.matrix_world.copy()
    arr=np.empty(3*len(ob.data.vertices),dtype='f4')
    ob.data.vertices.foreach_get('co',arr)
    verts=arr.reshape(-1,3).astype('f8')*units
    assert np.allclose(np.asarray(initial),np.eye(4))
    matrix,offset=assemble_projection(key,verts,box)
    for flip in ([False,True] if key in ('boot','glove','sleeve') else [False]):
        target=ob
        m=np.eye(4);m[:3,:3]=matrix*units;m[:3,3]=offset
        if flip:
            target=ob.copy();scene.collection.objects.link(target);target.name=key+'_mirror'
            m[0]*=-1;m[0,3]+=2*d['mirrorX']
        target.matrix_world=Matrix(m.tolist())
        objects.append(target)
        x=verts@(m[:3,:3].T/units)+m[:3,3]
        lower=x.min(0);upper=x.max(0)
        cleft=[lower[0],upper[0],-upper[2],-lower[2],lower[1],upper[1]]
        print(key,flip,'measured',np.round(cleft,2),flush=True)
        stats[target.name]=dict(source=path,name=name,flip=flip,source_size=len(verts),faces=len(target.data.polygons),source_bounds=[verts.min(0).tolist(),verts.max(0).tolist()],matrix=m.tolist(),bounds=cleft)
    del verts,arr,x
scene.camera=bpy.data.objects.new('Orthographic fit test',bpy.data.cameras.new('Orthographic fit test'))
scene.collection.objects.link(scene.camera)
cam=scene.camera
cam.data.type='ORTHO'
cam.data.ortho_scale=resolution[1]
cam.data.clip_start=1
cam.data.clip_end=10000
scene.render.engine='BLENDER_WORKBENCH'
scene.render.resolution_x,scene.render.resolution_y=resolution
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGBA'
scene.render.film_transparent=True
scene.view_settings.view_transform='Standard'
style=scene.display.shading
style.light='FLAT';style.color_type='VERTEX'
style.show_object_outline=False
scene.display.render_aa='8'
scene.render.use_file_extension=True
with (output/'measured_positions.json').open('x',encoding='utf8') as f:json.dump(stats,f,ensure_ascii=False,indent=2)
for view in [0,45,90,180]:
    a=math.radians(view)
    axis=Vector((math.sin(a),-math.cos(a),0.))
    cam.location=Vector((resolution[0]/2,0.,-resolution[1]/2))+axis*3000
    cam.rotation_euler=(-axis).to_track_quat('-Z','Y').to_euler()
    for mode in ('rgb','grey') if view in [0,45] else ('rgb',):
        if mode=='grey':
            style.color_type='SINGLE';style.single_color=(.72,.7,.7);style.light='STUDIO';style.show_cavity=True
        else:
            style.color_type='VERTEX';style.light='FLAT';style.show_cavity=False
        dst=output/f'projection_{mode}_{view:03}.png'
        assert not dst.exists()
        scene.render.filepath=str(dst)
        bpy.ops.render.render(write_still=True)
        print('projected',view,mode,flush=True)
