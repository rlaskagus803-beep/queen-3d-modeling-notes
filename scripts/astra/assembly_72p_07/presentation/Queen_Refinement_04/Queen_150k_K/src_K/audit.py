from pathlib import Path
import bpy,json,hashlib,struct
k=Path(__file__).resolve().parents[1];v=json.loads((k/'verification.json').read_text())
for ext in ['blend','glb']:
 f=k/('Queen_NoRose_150k.'+ext);raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==v[ext]['sha256']
d=json.loads(raw[20:20+struct.unpack_from('<I',raw,12)[0]])
assert all('COLOR_0' not in p['attributes'] for m in d['meshes'] for p in m['primitives'])
for m in d['materials']:
 if m.get('emissiveFactor') and 'emissiveTexture' not in m:print('constant',m['name'],m['emissiveFactor'])
bpy.ops.wm.open_mainfile(filepath=str(k/'Queen_NoRose_150k.blend'),load_ui=False)
obs=[o for o in bpy.context.scene.objects if o.type=='MESH']
assert sum(len(o.data.loop_triangles) for o in obs)==v['blend']['triangles']
for o in obs:
 if o.name.startswith(('Continuous','Skirt edge','Boot shaft','skirt','upper')):
  print(o.name,len(o.data.polygons),len(o.data.uv_layers),[n.image.name for n in o.active_material.node_tree.nodes if n.type=='TEX_IMAGE'])
print('OK',len(obs))
