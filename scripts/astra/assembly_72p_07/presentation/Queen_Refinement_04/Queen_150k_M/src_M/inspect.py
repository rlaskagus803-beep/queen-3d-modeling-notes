from pathlib import Path
src=(Path(__file__).resolve().parents[2]/'Queen_150k_L/src_L/releaseL.py').read_text(encoding='utf-8-sig')
exec(src[:src.index('for k in [')].replace('textures_L','textures_M'))
for k in ['boot','Boot shaft and tread','skirt','Continuous throat','curl_1','head','coat','upper']:
 m=O[k].data;p=profile(m);x,y,h=p.T
 print(k,len(p),p.min(0),p.max(0),list(tex(k).image.size),m.users)
 if 'oot' in k or k=='Continuous throat':print(np.unique(h.round(2),return_counts=True)[0][-15:],sum(h>1212.99))
 if k=='skirt':print(p[(h<530)&(abs(x-415)<42)&(y<0)][::3].round(1)[:40])

