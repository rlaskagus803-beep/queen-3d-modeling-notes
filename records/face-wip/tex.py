# Builds the erased-skin picture and the eye/mouth atlas.
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as N
z=np.load('/tmp/w/cap.npz');C=z['C'].astype('f4');T=z['T'];S=12;X0,H0=350,80
H,W=T.shape
def poly(pts):
    im=Image.new('L',(W,H),0);ImageDraw.Draw(im).polygon([((x-X0)*S,(h-H0)*S) for x,h in pts],fill=1);return np.asarray(im)>0
m=np.zeros((H,W),bool)
for s in (1,-1):
    X=lambda a:422.6+s*a
    m|=poly([(X(4.5),h) for h in (107,)]+[(X(7),103),(X(26),108),(X(53),112),(X(55),163),(X(45),161.5),(X(24),160.5),(X(10),159),(X(8),146),(X(4.5),130)])
m|=poly([(405.4,178.5),(439.8,178.5),(439.8,193.5),(405.4,193.5)])
m=N.binary_dilation(m,iterations=5)&(T>=0)
# also ignore the outline outside of the head
valid=(T>=0)&~m
filled=C.copy();acc=np.zeros_like(C);wt=np.zeros((H,W))
out=C.copy()
# Coarse to fine overlapped blurs (60,30,15,8,4,2 at 1254px original; 1254/931*218/... -> scaled to this raster)
k=S*218/931*1024/1254
known=valid.astype('f4');cur=None
for r in (60,30,15,8,4,2):
    sg=r*k
    w=N.gaussian_filter(known,sg);c=np.stack([N.gaussian_filter(C[:,:,i]*known,sg) for i in range(3)],-1)/np.maximum(w,1e-6)[:,:,None]
    a=np.clip(w/.18,0,1);a=(a*a*(3-2*a))[:,:,None]
    if cur is None:
        idx=N.distance_transform_edt(w<1e-3,return_distances=False,return_indices=True);cur=c[tuple(idx)];continue
    cur=cur*(1-a)+c*a
soft=N.gaussian_filter(m.astype('f4'),4);soft=np.where(m,1,soft)[:,:,None]
out=C*(1-soft)+cur*soft
idx=N.distance_transform_edt(T<0,return_distances=False,return_indices=True);out=out[tuple(idx)]
Image.fromarray(out.clip(0,255).astype('u1')).save('/tmp/w/out/face_skin.png')
# ---- atlas 2048x1024
A=np.zeros((1024,2048,3),'f4')+np.array([214,132,120])
art=np.asarray(Image.open('/tmp/w/front.png').convert('RGB')).astype('f4')
def grade(col):
    f=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
    r,g,b=np.moveaxis(col,-1,0)
    base=col*np.array([1.07,.975,1.05])+np.array([4.,-10.,-2.])
    base=base*(1.-f(g,133,30)[...,None]*[.54,.61,.56])
    gold=f(g-b,35,85)*f(r,145,210);return base+gold[...,None]*[11,12,-42]
# iris 512x624 at (0,0): ellipse centre 1260.5,889  r 74.5x84, highlights removed
g=art.copy();mk=np.zeros(g.shape[:2],bool);yy,xx=np.mgrid[:2048,:2048]
for cx,cy,rx,ry in [(1222,864,23,20),(1249,865,9,9),(1312,934,13,10)]:mk|=((xx-cx)/rx)**2+((yy-cy)/ry)**2<1
# remove highlights: use mirrored iris content where possible, else local smoothing
sub=np.s_[790:990,1170:1350];gs=g[sub].copy();ms=mk[sub]
mir=art[790:990][:,(2521-np.arange(1170,1350)).clip(0,2047)]
gs[ms]=mir[ms]
sm=N.gaussian_filter(ms.astype('f4'),1.5)[...,None];bl=np.stack([N.gaussian_filter(gs[...,i],2.5) for i in range(3)],-1);gs=np.where(ms[...,None],bl,gs)
g[sub]=gs
v,u=np.mgrid[0:624,0:512];ex=(u+.5)/256-1;ey=(v+.5)/312-1
px=1260.5+ex*74.5;py=889+ey*84
# top hidden under the lash: hold the row at y=843 and keep the dark ring
src=np.stack([N.map_coordinates(g[...,i],[np.maximum(py,843),px],order=1) for i in range(3)],-1)
src=grade(src)
rr=np.sqrt(ex**2+ey**2);topmask=np.clip((848-py)/14,0,1)
ring=np.array([52,22,20.]);t=np.clip((rr-.80)/.12,0,1)*topmask;src=src*(1-t[...,None])+ring*t[...,None]
dark=np.clip((846-py)/40,0,.55)[...,None];src=src*(1-dark)+np.array([48,20,22])*dark
t=np.clip((rr-.955)/.03,0,1)[...,None];src=src*(1-t)+ring*t
A[0:624,0:512]=src
# lash crop: x1130-1480,y770-990 x3 at (520,0)  -> edge colours bled outward from the traced mask
import json
P=json.load(open('/tmp/w/trace.json'))
def cell(x0,y0,x1,y1,k,at,polys,erode):
    w,h=int((x1-x0)*k),int((y1-y0)*k)
    im=Image.new('L',(w,h),0);d=ImageDraw.Draw(im)
    for p in polys:d.polygon([((a-x0)*k,(b-y0)*k) for a,b in p],fill=1)
    mm=N.binary_erosion(np.asarray(im)>0,iterations=erode)
    vv,uu=np.mgrid[0:h,0:w];c=np.stack([N.map_coordinates(art[...,i],[y0+(vv+.5)/k-.5,x0+(uu+.5)/k-.5],order=1) for i in range(3)],-1)
    c=grade(c);ix=N.distance_transform_edt(~mm,return_distances=False,return_indices=True);A[at[1]:at[1]+h,at[0]:at[0]+w]=c[tuple(ix)]
cell(1130,770,1480,990,3,(520,0),[P['lash']],4)
cell(1120,660,1450,735,3,(520,670),[P['brow']],4)
# swatches, 60px wide each at y 640.. in column 0-510
def sw(i,c):A[640:700,i*64:i*64+60]=c
cols=dict(fold=(214,132,120),mfold=(150,40,44),white=(255,255,255),low=(150,45,40),crease=(228,128,112),tooth=(250,246,244),tongue=(232,104,112),bowl=(120,26,34))
for i,c in enumerate(cols.values()):sw(i,c)
tt=np.linspace(0,1,120)[:,None,None];A[710:830,0:60]=np.array([172,146,166])*(1-tt)+np.array([244,236,244])*tt
tt=np.linspace(0,1,240)[None,:,None];A[840:880,0:240]=np.array([242,142,140])*(1-tt)+np.array([206,40,26])*tt
Image.fromarray(A.clip(0,255).astype('u1')).save('/tmp/w/out/face_parts.png')
