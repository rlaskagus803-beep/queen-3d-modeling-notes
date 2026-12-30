from pathlib import Path
import sys,json,numpy as np
from PIL import Image
from scipy import ndimage as nd
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')
def cut(path):
    a=np.asarray(Image.open(path).convert('RGB')).astype('f4')
    edge=np.r_[a[:6].reshape(-1,3),a[:,:6].reshape(-1,3),a[:,-6:].reshape(-1,3)]
    near=np.abs(a-np.median(edge,0)).max(2)<22
    lab,_=nd.label(near)
    out=set(np.unique(np.r_[lab[0],lab[:,0],lab[:,-1]]))-{0}
    m=nd.binary_opening(~np.isin(lab,list(out)),iterations=2)
    lab,n=nd.label(m)
    size=nd.sum(m,lab,range(1,n+1))
    m=lab==1+int(np.argmax(size))
    m=nd.binary_fill_holes(m)
    m=nd.binary_erosion(m,iterations=2).astype('f4')
    return a,nd.gaussian_filter(m,0.8)

def prep(tag):
    name=tag.replace('_','v')
    path=root/'flow'/f'{tag}.png'
    a=np.array(Image.open(path).convert('RGB')).astype('f4')
    edge=np.r_[a[:40].reshape(-1,3),a[-40:].reshape(-1,3)]
    blur=nd.gaussian_filter(a,(1.6,1.6,0))
    near=(np.abs(blur-np.median(edge,0)).max(2)<6.5)&(np.ptp(blur,axis=2)<11)
    lab,num=nd.label(near)
    outside=np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]])
    fg=~np.isin(lab,outside[outside!=0])
    lab,num=nd.label(fg)
    sizes=np.bincount(lab.ravel())[1:]
    ids=sizes.argsort()[::-1][:3]+1
    bounds=nd.find_objects(lab)
    coords=sorted([(bounds[j-1][1].start,bounds[j-1][1].stop,bounds[j-1][0].start,bounds[j-1][0].stop) for j in ids])
    print(name,coords,flush=True)
    cuts=[0,(coords[0][1]+coords[1][0])//2,(coords[1][1]+coords[2][0])//2,a.shape[1]]
    if not all(coords[i][1]<cuts[i+1] for i in range(3)):raise ValueError('Overlapping views')
    out=root/'source'/name
    out.mkdir(parents=True)
    imgs=[]
    names=('front','left','back')
    for i,view in enumerate(names):
        src=out/(view+'.png')
        Image.fromarray(a[:,cuts[i]:cuts[i+1]].astype('uint8')).save(src)
        img,mask=cut(src)
        if name.startswith('backhair'):
            part=near[:,cuts[i]:cuts[i+1]]
            dense=nd.binary_opening(~part,iterations=2)
            ll,n=nd.label(dense)
            keep=ll==np.bincount(ll.ravel())[1:].argmax()+1
            mask=nd.gaussian_filter(nd.binary_erosion(keep,iterations=2).astype('f4'),0.8)
        imgs.append((img,mask))
    normal(name,imgs)
    for spec in (root/'jobs').glob('prompt_'+tag.split('_')[0]+'_*.json'):
        text=spec.read_text().replace('"'+tag.split('_')[0]+'_','"'+name+'_')
        with (spec.parent/spec.name.replace(tag.split('_')[0],name)).open('x') as file:file.write(text)
def normal(name,imgs):
    names=('front','left','back')
    metrics={}
    for i,(a,m) in enumerate(imgs):
        view=names[i]
        y,x=np.where(m>0.5)
        y0,y1,x0,x1=y.min(),y.max()+1,x.min(),x.max()+1
        metrics[view]=list(map(int,(x0,y0,x1,y1,x1-x0,y1-y0)))
        if i==0:
            h0,k0=y1-y0,1024/1.1/max(y1-y0,x1-x0)
        k=k0*h0/(y1-y0)
        if k*(x1-x0)>1024: raise ValueError('Side exceeds width')
        cx,cy=(x0+x1)/2,(y0+y1)/2
        t=(0.5/k,0,cx-512/k,0,0.5/k,cy-512/k)
        ch,hi=[],[]
        for c in np.moveaxis(a*m[...,None],-1,0):
            big=Image.fromarray(c,'F').transform((2048,2048),Image.AFFINE,t,Image.BILINEAR)
            hi.append(np.asarray(big))
            ch.append(np.asarray(big.resize((1024,1024),Image.BOX)))
        for c,tag in ((ch,''),(hi,'_2048')):
            q=np.dstack(c).clip(0,255).round().astype('u1')
            dest=root/'input'/f'{name}_{view}{tag}.png'
            with dest.open('xb') as f:Image.fromarray(q).save(f,format='PNG')
    h=[a[-1] for a in metrics.values()]
    print(name,metrics,'spread',100*(max(h)-min(h))/max(h),flush=True)
    with (root/'qa'/f'{name}_input.json').open('x') as f:json.dump(metrics,f,indent=2)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        prep(tag)
