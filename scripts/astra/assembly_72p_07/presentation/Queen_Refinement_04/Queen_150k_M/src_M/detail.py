from pathlib import Path
src=(Path(__file__).resolve().parents[2]/'Queen_150k_L/src_L/releaseL.py').read_text(encoding='utf-8-sig')
exec(src[:src.index('for k in [')].replace('textures_L','textures_M'))
m=O['Boot shaft and tread'].data;p=profile(m)
print(p[-8:],[(f.vertices[:]) for f in m.polygons[-5:]])
print([(v.index,len([e for e in m.edges if v.index in e.vertices[:]])) for v in m.vertices if p[v.index,2]>1200][:12])
print([o.name for o in O if 'end' in o.name])
