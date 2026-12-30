"""Read-only dump of a blend: textures and per-object geometry as npz."""
import bpy, sys, numpy as np
from pathlib import Path
a = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.open_mainfile(filepath=a[0], load_ui=False)
D = Path(a[1]); D.mkdir(parents=True, exist_ok=True)
for o in bpy.context.scene.objects:
    if o.type != 'MESH' or len(o.data.polygons) < 20 or not o.data.uv_layers: continue
    m = o.data; k = o.name.replace(' | ', '_').replace(' ', '_')
    m.calc_loop_triangles()
    t = np.array([x.loops[:] for x in m.loop_triangles])
    lv = np.array([l.vertex_index for l in m.loops])
    np.savez(D / (k + '.npz'), v=np.array([(o.matrix_world @ v.co)[:] for v in m.vertices]) / (1.7/1216) + [414.6, 0, -1215],
             f=lv[t], uv=np.array([u.uv[:] for u in m.uv_layers.active.data])[t], n=np.array([c.vector[:] for c in m.corner_normals])[t])
    im = next((n.image for n in o.active_material.node_tree.nodes if n.type == 'TEX_IMAGE'), None)
    if im:
        im.filepath_raw = str(D / (k + '.png')); im.file_format = 'PNG'; im.save()
    print('OUT', k, len(t))
