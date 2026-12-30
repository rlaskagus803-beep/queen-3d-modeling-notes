from pathlib import Path
src=(Path(__file__).resolve().parents[2]/'Queen_150k_L/src_L/releaseL.py').read_text(encoding='utf-8-sig')
exec(src[:src.index('for k in [')].replace('textures_L','textures_M'))
m=O['skirt'].data
for f in m.polygons:
 x,y,h=np.array(f.center[:])/[u,u,-u]+[414.6,0,1215]
 if abs(x-414)<18 and y<-70 and h<520:print(round(x),round(y),round(h),np.round(f.normal[:],2))
