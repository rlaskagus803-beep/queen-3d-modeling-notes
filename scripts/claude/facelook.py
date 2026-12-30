"""face3.pkl을 블렌더로 짓고 찍는다. blender -b --factory-startup -P facelook.py -- 출력.png [열쇠=값,...;...] 저장할.blend"""
import bpy, sys, math, os, pickle, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; R = 'D:/ai-tools/queen-local3d-1229/'; bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene
def build(P):
    mats = {}
    for n in ('col', 'iris'):
        m = bpy.data.materials.new(n); m.use_nodes = True; T = m.node_tree; b = T.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = .6
        t = T.nodes.new('ShaderNodeVertexColor'); t.layer_name = 'Col'
        T.links.new(t.outputs['Color'], b.inputs['Base Color']); mats[n] = m
    O = {}
    for k, p in P.items():
        m = bpy.data.meshes.new(k); m.from_pydata(p['v'].tolist(), [], np.asarray(p['f']).tolist()); o = bpy.data.objects.new(k, m); S.collection.objects.link(o); c = m.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); C = p['c']
        c.data.foreach_set('color', np.c_[C, np.ones(len(C))].astype('f').ravel()); m.color_attributes.active_color = c; m.polygons.foreach_set('use_smooth', [True] * len(m.polygons)); m.materials.append(mats[p['mat']])
        if p['uv'] is not None:
            u = m.uv_layers.new(name='UV'); li = np.empty(len(m.loops), 'i4'); m.loops.foreach_get('vertex_index', li); u.data.foreach_set('uv', p['uv'][li].astype('f').ravel())
        if p['keys']:
            o.shape_key_add(name='Basis')
            for n, x in p['keys'].items(): q = o.shape_key_add(name=n); q.data.foreach_set('co', x.astype('f').ravel()); q.value = 0
        O[k] = o
    return O
def setk(O, d):
    for o in O.values():
        if o.data.shape_keys:
            for q in o.data.shape_keys.key_blocks[1:]: q.value = d.get(q.name, 0)
if __name__ == '__main__':
    O = build(pickle.load(open(R + 'work/face3.pkl', 'rb')))
    S.render.engine = 'BLENDER_WORKBENCH'; h = S.display.shading; h.light = 'FLAT'; S.display.render_aa = '16'; S.view_settings.view_transform = 'Standard'; S.world = bpy.data.worlds.new('w'); S.world.color = (.75, .75, .77); h.color_type = 'TEXTURE'
    h.color_type = 'VERTEX'
    c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(c); S.camera = c; c.data.type = 'ORTHO'; c.data.clip_end = 100; Z = 640; S.render.resolution_x = S.render.resolution_y = Z
    # 홍채는 재질 색(그림)으로 따로 찍어 겹친다
    def shoot(t, y, sc, z0, p=0):
        t, p = math.radians(t), math.radians(p); d = Vector((math.sin(t) * math.cos(p), -math.cos(t) * math.cos(p), math.sin(p))); c.data.ortho_scale = sc; c.location = Vector((0, 0, z0)) + d * 10; c.rotation_euler = (math.pi / 2 - p, 0, t); 
        S.render.filepath = R + 'work/s/_fl.png'; bpy.ops.render.render(write_still=True); i = bpy.data.images.load(S.render.filepath, check_existing=False); x = np.array(i.pixels[:]).reshape(Z, Z, 4); bpy.data.images.remove(i); return x
    rows = []
    for spec in a[1].split(';'):
        setk(O, dict((x.split('=')[0], float(x.split('=')[1])) for x in spec.split(',') if '=' in x)); rows.append(np.hstack([shoot(0, 0, .60, .0), shoot(35, 0, .60, .0), shoot(80, 0, .60, .0), shoot(0, 0, .22, -.1)]))
    A = np.vstack(rows[::-1]); im = bpy.data.images.new('o', A.shape[1], A.shape[0]); im.pixels = A.ravel(); im.filepath_raw = a[0]; im.file_format = 'PNG'; im.save()
    if len(a) > 2: setk(O, {}); [o.modifiers.clear() for o in O.values()]; bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=a[2])
