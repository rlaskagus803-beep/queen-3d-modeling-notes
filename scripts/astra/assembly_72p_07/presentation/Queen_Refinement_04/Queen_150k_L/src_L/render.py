from mathutils import Vector
from pathlib import Path
import bpy,numpy as np,hashlib,json
pub=Path(__file__).resolve().parents[1];base=pub.parent
gl=pub/'Queen_NoRose_150k.glb'
assert hashlib.sha256(gl.read_bytes()).hexdigest()==json.loads((pub/'verification.json').read_text())['glb']['sha256']
bpy.ops.wm.read_factory_settings(use_empty=True)
assert not bpy.context.scene.objects
bpy.ops.import_scene.gltf(filepath=str(gl))
srcK=(base/'Queen_150k_K/src_K/release.py').read_text(encoding='utf8')
exec(srcK[srcK.index('src=(base'):])

