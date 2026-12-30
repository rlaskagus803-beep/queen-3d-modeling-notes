from prepare_sheet import *
from scipy.optimize import minimize
def bangs(view):
    a=np.asarray(Image.open(root/'flow'/f'bangs_{view}.png').convert('RGB').resize((1024,1024),Image.Resampling.BOX),dtype='f4')
    p=np.asarray(Image.open(root/'ref'/f'smooth64-{view}.png').convert('RGB'),dtype='f4')
    blurred=nd.uniform_filter(a,size=(3,3,1))
    hair=(np.ptp(blurred,axis=2)>20)|(blurred.min(axis=2)>172)
    head=np.max(abs(p-128),axis=2)>1.5
    ys,xs=np.where((~hair)&head)
    b=p.mean(2).astype('f8')-128
    target=a.mean(2).astype('f8')[ys,xs]-128
    def corr(pars,idx):
        ds,dx,dy=pars
        s=1+ds/1024
        v=nd.map_coordinates(b,[(ys[idx]-512-dy)/s+512,(xs[idx]-512-dx)/s+512],order=1)
        return float(-np.corrcoef(target[idx],v)[0,1])
    ident=[0.,0.,0.]
    fit=minimize(corr,ident,args=(slice(None,None,10),),method='Powell')
    ds,dx,dy=fit.x
    s=1+ds/1024
    print(view,'correlation',-corr(ident,slice(None)),-corr(fit.x,slice(None)),'scale',s,'dx',dx,'dy',dy)
    mapped=nd.affine_transform(head,np.eye(2)/s,[512-(512+dy)/s,512-(512+dx)/s],order=0)
    keep=nd.binary_erosion(hair|nd.binary_fill_holes(mapped),iterations=1)
    return a,nd.gaussian_filter(keep.astype('f4'),.8)
normal("fringe",[bangs(v) for v in ('front','left','back')])
