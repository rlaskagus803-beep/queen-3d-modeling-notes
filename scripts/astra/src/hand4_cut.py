from prepare_sheet import *
def crown(src):
    a,m=cut(src)
    edge=np.r_[a[:6].reshape(-1,3),a[:,:6].reshape(-1,3),a[:,-6:].reshape(-1,3)]
    near=np.abs(a-np.median(edge,0)).max(2)<14
    lab,_=nd.label(near)
    count=np.bincount(lab.ravel())
    ids=np.where(count>300)[0]
    ids=np.setdiff1d(ids,np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]]))
    print('crown windows',len(ids))
    keep=(m>.5)&~np.isin(lab,ids[ids!=0])
    return a,nd.gaussian_filter(keep.astype('f4'),.8)
for name in sys.argv[1:]:
    sides=('front',) if name=='crown' else ('front','left','back')
    imgs=[]
    for side in sides:
        path=root/'flow'/f'{name}_{side}{3 if side == "left" else 4 if side == "back" else ""}.png'
        imgs.append(crown(path) if name=='crown' else cut(path))
    normal(name+"v4",imgs)
