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

rev=setting/'surface_B'
patch={'backhair':(3.,7.),'head':(3.,6.),'fringe':(3.,6.)}

from PIL import Image
from scipy import ndimage as N
fullD=setting/'Queen_150k_D'
stage=setting/'surface_G'
def base_model(key):
    q=np.load((rev if key=='head' else pub)/'models'/(key+'.npz'))
    v,f,uv,norm=[q[n] for n in ['v','f','uv','normal']]
    if key=='upper':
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
    if key=='head':
        t=np.clip((-v[:,2]-213)/10,0,1)
        v[:,0]+=.16*t*(422.6-v[:,0])
        v[:,1]+=.24*t*(-5.5-v[:,1])
    return v,f,uv,norm
def chart(f,u,s):
    q=u[f]*s-.5
    chartid=np.full((s,s),-1,dtype='i4')
    coeff=np.zeros((s,s,2),dtype='f4')
    amin=np.ceil(q.min(1)).astype('i4').clip(0,s-1)
    amax=np.floor(q.max(1)).astype('i4').clip(0,s-1)
    for i,(a,b,c) in enumerate(q):
        x0,y0=amin[i]
        x1,y1=amax[i]
        if x1<x0 or y1<y0:continue
        dx,dy=b-a;ex,ey=c-a
        det=dx*ey-dy*ex
        if det==0:continue
        y,x=np.ogrid[y0:y1+1,x0:x1+1]
        s1=((x-a[0])*ey-(y-a[1])*ex)/det
        s2=((y-a[1])*dx-(x-a[0])*dy)/det
        ok=(s1>=0)&(s2>=0)&(s1+s2<=1)
        chartid[y0:y1+1,x0:x1+1][ok]=i
        coeff[y0:y1+1,x0:x1+1,0][ok]=s1[ok]
        coeff[y0:y1+1,x0:x1+1,1][ok]=s2[ok]
    return chartid,coeff

def fade(x,a,b):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)

stage.mkdir(exist_ok=True)
key=sys.argv[1]
v,f,uv,norm=base_model(key)
def unit(a):return a/np.maximum(1e-8,np.linalg.norm(a,axis=1)[:,None])
x,y,z=v.copy().T;h=-z
if key=='head':
    # Sink the posterior neck stump into the upper torso, retaining the jaw silhouette.
    w=fade(h,198,215)*fade(y,-35,-13)
    v[:,0]+=w*.48*(422.6-x)
    v[:,1]+=w*.47*(-7-y)
    v[:,2]+=w*1.7
else:
    w=fade(h,232,222)*fade(h,205,213)
    v[:,0]+=w*.16*(x-422.6)
    v[:,2]+=fade(h,224,210)*6.2
    v[:,1]-=w*(2.4+fade(np.abs(x-422.6),14,4)*2.)
    # Ray hit at 413.7, -28.3, -253.3 on inverted face 10121. Reposition all split UV duplicates.
    for vi,coords in [(10708,(411.79,-27.65,-251.45)),(10712,(414.66,-27.57,-252.25)),(10715,(413.67,-26.81,-250.13)),(10824,(417.23,-26.72,-249.06))]:
        same=np.linalg.norm(v-v[vi],axis=1)<.001
        v[same]=coords;norm[same]=unit(norm[same]*.55+np.array([0,-.45,.045]))
    vids=f[10121];tri=v[vids];check=np.cross(tri[1]-tri[0],tri[2]-tri[0])
    print("corrected triangle",vids.tolist(),check);assert check[1]<0
    # Blend normal field at the upper neck while leaving the lower collar trim untouched.
    pwell=unit(np.stack([(v[:,0]-422.6)*.85,(v[:,1]+5.),4+np.zeros(len(x))],1))
    norm=unit(norm+(pwell-norm)*(.72*w)[:,None])
with (stage/(key+'.npz')).open('xb') as h:np.savez(h,v=v,f=f,uv=uv,normal=norm)
src=np.array(Image.open(rev/'textures'/(key+'_finish.png')).convert('RGB'))
S=len(src)
ch,co=chart(f,uv,S)
print(key,S,flush=True)
art=np.asarray(Image.open('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전단계보충_01/input/head_front_2048.png').convert('RGB')).astype('f4')
# Fixed source pixels. Single cubic spline prefilter for direct UV transfer.
filtered=np.stack([N.spline_filter(art[:,:,l],output='f4') for l in range(3)],axis=2)
def sample(u,t):
    return np.stack([N.map_coordinates(filtered[:,:,l],[t,u],order=3,mode='nearest',prefilter=False) for l in range(3)],1)
for top in range(0,S,64):
    ix=ch[top:top+64];mask=ix>=0
    if not mask.any():continue
    tri=f[ix[mask]];b=co[top:top+64][mask]
    xyz=np.einsum('ij,ijk->ik',np.c_[1-b.sum(1),b],v[tri]);x,y,z=xyz.T;h=-z
    dx=x-422.6;ax=np.abs(dx)
    pix=src[top:top+64][mask].astype('f4')
    if key=='head':
        side=np.where(dx>0,1.,-1.)
        iris=26.65+.55*side
        # Preserve position, tilt and lid proportions of the full-body reference.
        q=ax-iris
        t=h-(146.15-1.15*side)+.055*q
        blend=fade(ax,6,11)*fade(ax,55,50)*fade(t,-16,-12.3)*fade(t,17.5,11.8)*fade(y,-20,-30)
        edge=fade(ax,42,48)*fade(ax,55,51)*fade(t,-10,-6)*fade(t,11,5)*fade(y,-18,-25)
        pix+=(np.array([219,130,137])-pix)*edge[:,None]
        active=blend>0
        U=1023.5+side*(236.3+q*8.65)
        T=889+t*8.5
        if active.any():
            col=sample(U[active],T[active]);r,g,b=col.T
            # Match original warm dark wing, amber core and pink surrounding skin.
            base=col*np.array([1.07,.975,1.05])+np.array([4.,-10.,-2.])
            sk=fade(r,149,223)*fade(r-g,12,31)*fade(b-g,-65,-16)
            base+=sk[:,None]*[6,-6,16]
            dark=fade(g,133,30)
            base*=1.-dark[:,None]*[.54,.61,.56]
            gold=fade(g-b,35,85)*fade(r,145,210)
            base+=gold[:,None]*[11,12,-42]
            ir=np.sqrt(((U[active]-1023.5-side[active]*236)/80.)**2+((T[active]-888)/90)**2)
            base*=1.-(.26*fade(ir,1.04,.87)*fade(T[active],916,875)*fade(g,195,152))[:,None]
            base+=(np.array([237,157,164])-base)*(fade(g,89,164)*fade(r-g,10,44)*fade(g-b,38,15)*.37)[:,None]
            spec=fade(g,220,246)*fade(b,190,240)
            base+=spec[:,None]*(np.array([255,251,249])-base)
            pix[active]+=(base-pix[active])*blend[active,None]
        t=h-186.5+dx*.039
        blend=fade(ax,17.7,13.6)*fade(t,-6,-2.5)*fade(t,6,2.9)*fade(y,-32,-43)
        active=blend>0
        if active.any():
            col=sample(1023.5+dx[active]*9.6,1260+t[active]*8.65)
            r,g,b=col.T
            mark=fade(g,164,86)
            base=col*np.array([1.105,1.02,1.13])+[2,4,4]
            base+=mark[:,None]*[14,-22,-4]
            pix[active]+=(base-pix[active])*blend[active,None]
    r,g,b=pix.T
    # The same continuous world-space skin field bridges the two original meshes.
    if key=='head':
        neck=fade(y,-40,-23)*fade(h,190,207)
    else:
        bound=252.-np.minimum(1.,np.abs(x-417.)/22)**.58*16.5
        neck=fade(h,bound+2,bound-5)*np.maximum(fade(h,233,228),fade(r,115,180)*fade(b,62,123))
    if key=='upper':
        # Clear the isolated dark texel triangle above the gold edge.
        neck=np.maximum(neck,fade(np.abs(x-414.9),2.6,1)*fade(h,248,253)*fade(h,256,255)*fade(y,-12,-19))
    warm=fade(h,204,241)
    shade=fade(np.abs(dx),5,24)+.6*fade(y,-18,10)
    goal=np.stack([201+48*warm-11*shade,119+53*warm-11*shade,119+56*warm-8*shade],1)
    pix+=(goal-pix)*neck[:,None]
    src[top:top+64][mask]=np.clip(np.rint(pix),0,255).astype('u1')
pad=N.distance_transform_edt(ch<0,return_indices=True,return_distances=False)
dst=stage/(key+'.png');assert not dst.exists()
Image.fromarray(src[tuple(pad)]).save(dst,compress_level=2);print(key,dst.stat().st_size)
