"""blender -b -P build.py -- <K blend> <texture dir> <out dir>
Same meshes as K. Materials become unlit (72p document p.33 item 1, p.41 item 1)."""
import bpy, sys, json, hashlib, numpy as np
from pathlib import Path
a = sys.argv[sys.argv.index('--') + 1:]
tex, dst = Path(a[1]), Path(a[2])
dst.mkdir(parents=True)
bpy.ops.wm.open_mainfile(filepath=a[0], load_ui=False)
O = bpy.context.scene.objects
cache = {}


def unlit(name, path):
    if name in cache:
        return cache[name]
    m = bpy.data.materials.new('Finish ' + name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputMaterial')
    b = nt.nodes.new('ShaderNodeBackground')
    t = nt.nodes.new('ShaderNodeTexImage')
    t.image = bpy.data.images.load(str(path))
    t.image.pack()
    nt.links.new(t.outputs[0], b.inputs[0])
    nt.links.new(b.outputs[0], o.inputs[0])
    m.use_backface_culling = False
    cache[name] = m
    return m


def ball(name, stops, light, spec):
    """small painted ball picture, looked up by surface direction"""
    p = dst / (name + '.png')
    n = 128
    y, x = np.mgrid[:n, :n]
    x = (x + .5) / n * 2 - 1
    z = (y + .5) / n * 2 - 1
    r = np.minimum(np.hypot(x, z), .999)
    f = np.sqrt(1 - r * r)
    d = np.clip(x * light[0] + f * light[1] + z * light[2], -1, 1)
    t = np.clip(.16 + .78 * d, 0, 1) + spec * np.clip(d, 0, 1) ** 30
    s = np.array(stops) / 255
    c = np.stack([np.interp(t, [.05, .3, .55, .85, 1.1], s[:, j]) for j in range(3)] + [np.ones_like(t)], -1)
    im = bpy.data.images.new(name, n, n)
    im.pixels.foreach_set(c.astype('f').ravel())
    im.filepath_raw = str(tex / (name + '.png'))
    im.file_format = 'PNG'
    im.save()
    return tex / (name + '.png')


L = np.array([-.35, .65, .67])
L /= np.linalg.norm(L)
PEARL = [(150, 112, 122), (205, 170, 178), (240, 218, 224), (252, 242, 245), (255, 255, 255)]
GOLD = [(52, 26, 6), (128, 78, 26), (190, 134, 56), (236, 190, 104), (255, 240, 192)]
BLOND = [(98, 44, 14), (170, 100, 56), (232, 172, 134), (252, 212, 188), (255, 240, 226)]
RED = np.load(tex / 'skirt_mid.npy')
smalls = [('Pearl', 'pearl', PEARL, .5), ('Coat stud', 'stud', GOLD, .4), ('Cuff stud', 'stud', GOLD, .4),
          ('Pendant', 'stud', GOLD, .4), ('Braid', 'braid', BLOND, .1), ('Rear inner lock', 'braid', BLOND, .1)]
big = {'Continuous throat': 'throat', 'sleeve | reflected': 'sleeve', 'glove | reflected': 'glove', 'boot | reflected': 'boot',
       'updo | reflected': 'updo_reflected'}
flat = {'Boot shaft and tread': (24, 17, 18), 'Skirt edge patches': tuple(RED)}
for o in list(O):
    if o.type in ('LIGHT', 'CAMERA'):
        bpy.data.objects.remove(o, do_unlink=True)
        continue
    if o.type != 'MESH':
        continue
    me = o.data
    if me.users > 1:
        me = o.data = me.copy()
    hit = next((s for s in smalls if o.name.startswith(s[0])), None)
    if hit:
        path = tex / (hit[1] + '.png')
        if not path.exists():
            ball(hit[1], hit[2], L, hit[3])
        while me.uv_layers:
            me.uv_layers.remove(me.uv_layers[0])
        uv = me.uv_layers.new(name='Ball')
        R = o.matrix_world.to_3x3().inverted().transposed()
        ns = [(R @ v.normal).normalized() for v in me.vertices]
        for l in me.loops:
            q = ns[l.vertex_index]
            uv.data[l.index].uv = (.5 + .485 * q.x, .5 + .485 * q.z)
        for f in me.polygons:
            f.use_smooth = True
        m = unlit(hit[1], path)
    else:
        f = next((k for k in flat if o.name.startswith(k)), None)
        if f:
            path = tex / (f.replace(' ', '_') + '.png')
            if not path.exists():
                im = bpy.data.images.new(f, 16, 16)
                im.pixels.foreach_set(np.tile(np.r_[np.array(flat[f]) / 255, 1], (256, 1)).astype('f').ravel())
                im.filepath_raw = str(path)
                im.file_format = 'PNG'
                im.save()
            m = unlit(f, path)
        else:
            k = big.get(o.name, o.name)
            m = unlit(k, tex / (k + '.png'))
    me.materials.clear()
    me.materials.append(m)
bpy.data.orphans_purge(do_recursive=True)
bpy.context.scene['description'] = 'Queen finish on K | same geometry, unlit textures | static, rose omitted'
bl, gl = dst / 'Queen_NoRose_150k.blend', dst / 'Queen_NoRose_150k.glb'
bpy.ops.wm.save_as_mainfile(filepath=str(bl), compress=True)
bpy.ops.export_scene.gltf(filepath=str(gl), export_format='GLB', export_animations=False, export_vertex_color='NONE')


def stat():
    ob = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    for o in ob:
        o.data.calc_loop_triangles()
    ims = {n.image for o in ob for s in o.material_slots for n in s.material.node_tree.nodes if n.type == 'TEX_IMAGE'}
    return dict(meshes=len(ob), triangles=sum(len(o.data.loop_triangles) for o in ob), images=len(ims))


info = {'blend': stat()}
raw = gl.read_bytes()
js = json.loads(raw[20:20 + int.from_bytes(raw[12:16], 'little')])
info['unlit'] = [sum('KHR_materials_unlit' in m.get('extensions', {}) for m in js['materials']), len(js['materials'])]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(gl))
info['glb_reopened'] = stat()
info['sha256'] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (bl, gl)}
(dst / 'verification.json').write_text(json.dumps(info, indent=2))
print('INFO', info)
