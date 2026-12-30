"""blender -b -P build_F.py -- <surface dir> <out dir> : swap head, upper and neck in a copy of J."""
import sys, json, struct
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *
import bpy
args = sys.argv[sys.argv.index('--') + 1:]
surf, dst = Path(args[0]), Path(args[1])
dst.mkdir(parents=True)
bpy.ops.wm.open_mainfile(filepath=str(J / 'Queen_NoRose_150k.blend'), load_ui=False)


def image(path):
    im = bpy.data.images.load(str(path))
    im.pack()
    return im


def mesh(name, d, mat):
    v, f = d['v'], d['f'].astype('i4')
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set('co', locate(v).astype('f4').ravel())
    me.loops.add(f.size)
    me.loops.foreach_set('vertex_index', f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set('loop_start', np.arange(len(f), dtype='i4') * 3)
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', np.ones(len(f), dtype=bool))
    uv = d['uv'].copy()
    uv[:, 1] = 1 - uv[:, 1]
    me.uv_layers.new(name='Atlas').data.foreach_set('uv', uv[f].astype('f4').ravel())
    me.normals_split_custom_set_from_vertices(d['normal'].tolist())
    me.materials.append(mat)
    return me


def swap(key, tex=None):
    ob = bpy.data.objects[key]
    mat = ob.data.materials[0]
    if tex:
        node = next(n for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE')
        old = node.image
        node.image = image(tex)
        if not old.users:
            bpy.data.images.remove(old)
    old = ob.data
    ob.data = mesh(key + ' neck05', load(surf / (key + '.npz')), mat)
    bpy.data.meshes.remove(old)


swap('head')
swap('upper', surf / 'upper.png')
# boots: rounded opening. Both sides use the same local mesh.
import boot_F
old = bpy.data.objects['boot'].data      # one mesh shared by both feet
old.user_remap(mesh('boot neck05', load(surf / 'boot.npz'), old.materials[0]))
bpy.data.meshes.remove(old)
shape = load(surf / 'boot_shape.npz')
for me in {bpy.data.objects[k].data for k in ['Boot shaft and tread', 'Boot shaft and tread | reflected']}:
    p = np.empty(len(me.vertices) * 3, 'f4')
    me.vertices.foreach_get('co', p)
    p = p.reshape(-1, 3).astype(float)
    q = boot_F.shape(np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1), shape)
    print('BUILT shaft points moved', int((np.abs(np.stack([q[:, 0], -q[:, 2], q[:, 1]], 1) - p).max(1) > 1e-5).sum()))
    me.vertices.foreach_set('co', np.stack([q[:, 0], -q[:, 2], q[:, 1]], 1).astype('f4').ravel())
    me.update()
col = bpy.data.objects['Continuous throat'].users_collection[0]
for k in ['Continuous throat', 'Collar braid']:
    bpy.data.objects.remove(bpy.data.objects[k], do_unlink=True)


def textured(name, rough, metal, glow, tex):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bs = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bs.inputs['Roughness'].default_value = rough
    bs.inputs['Metallic'].default_value = metal
    bs.inputs['Emission Strength'].default_value = glow
    n = m.node_tree.nodes.new('ShaderNodeTexImage')
    n.image = image(tex)
    for s in ['Base Color', 'Emission Color']:
        m.node_tree.links.new(n.outputs['Color'], bs.inputs[s])
    return m


for key, name, par in [('neck', 'Neck', (.64, 0, .38)), ('trim', 'Collar edge', (.31, .55, .16))]:
    if (surf / (key + '.npz')).exists():
        ob = bpy.data.objects.new(name, mesh(name, load(surf / (key + '.npz')), textured(name, *par, surf / (key + '.png'))))
        col.objects.link(ob)
bpy.data.orphans_purge(do_recursive=True)
bpy.context.scene['description'] = 'Queen | J copy with neck, collar and boot openings rebuilt | Static, rose omitted'
bpy.ops.wm.save_as_mainfile(filepath=str(dst / 'Queen_NoRose_150k.blend'), compress=True)
bpy.ops.object.select_all(action='DESELECT')
for ob in col.objects:
    ob.select_set(True)
glb = dst / 'Queen_NoRose_150k.glb'
bpy.ops.export_scene.gltf(filepath=str(glb), export_format='GLB', use_selection=True, export_texcoords=True, export_normals=True,
                          export_materials='EXPORT', export_vertex_color='MATERIAL', export_cameras=False, export_lights=False, export_animations=False)
# Vertex-colour materials export with white emission. J corrected the factor by hand; carry the same values.
fix = json.loads((J / 'GLB_emission.json').read_text(encoding='utf8'))
raw = glb.read_bytes()
n = struct.unpack('<I', raw[12:16])[0]
js = json.loads(raw[20:20 + n])
done = []
for m in js['materials']:
    if m['name'].removeprefix('Trial ') in fix:
        m['emissiveFactor'] = fix[m['name'].removeprefix('Trial ')][1]
        done.append(m['name'])
txt = json.dumps(js, ensure_ascii=False, separators=(',', ':')).encode()
txt += b' ' * (-len(txt) % 4)
rest = raw[20 + n:]
glb.write_bytes(raw[:8] + struct.pack('<III', 20 + len(txt) + len(rest), len(txt), 0x4E4F534A) + txt + rest)
tri = sum(len(o.data.loop_triangles) for o in col.objects if o.type == 'MESH')
print('BUILT', dst, 'emission', done, 'triangles', tri)
