from pathlib import Path
src=(Path(__file__).resolve().parents[2]/'Queen_150k_L/src_L/releaseL.py').read_text(encoding='utf-8-sig')
exec(src[:src.index('for k in [')].replace('textures_L','textures_M'))
for k in ['boot','Boot shaft and tread','Pendant','skirt']:
 p=profile(O[k].data);x,y,h=p.T
 if k=='Pendant':print(p.min(0),p.max(0))
 elif k=='skirt':print(np.unique(p[(abs(x-415)<10)&(h<520)&(y<-50)].round(0),axis=0)[::3])
 else:
  for i in range(-180,10,10):
   a=x[(y>=i)&(y<i+10)&(h>1212)]
   if len(a):print(k,i,round(a.min()),round(a.max()),len(a))
