"""queen.pkl을 지어 찍는다(그림 색만, CPU). blender -b --factory-startup -P qlook.py -- 출력머리 방향들(예: 0,40,90,180) 틀(cx,cz,크기) 해상도 [저장.blend] [열쇠=값,..]"""
import bpy, sys, math, pickle, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; R = 'D:/ai-tools/queen-local3d-1229/'; bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; P = pickle.load(open(R + 'work/p/' + (__import__('os').environ.get('QP') or 'queen.pkl'), 'rb')); K = dict(x.split('=') for x in a[5].split(',')) if len(a) > 5 else {}; K = {k: float(x) for k, x in K.items()}; G = len(a) > 6 and a[6] == 'gray'; ID = len(a) > 6 and a[6] == 'id'; MT = {}
def mat(k, img=None):
    m = bpy.data.materials.new(k); m.use_nodes = True; T = m.node_tree; T.nodes.clear(); o = T.nodes.new('ShaderNodeOutputMaterial'); e = T.nodes.new('ShaderNodeEmission' if not G else 'ShaderNodeBsdfDiffuse'); T.links.new(e.outputs[0], o.inputs[0])
    if G: e.inputs[0].default_value = (.6, .58, .58, 1); return m
    if img: t = T.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(R + 'work/p/' + img, check_existing=True)
    else: t = T.nodes.new('ShaderNodeVertexColor'); t.layer_name = 'Col'
    T.links.new(t.outputs[0], e.inputs[0]); return m
if ID:
    for k, p in P.items(): p.pop('img', None); p['c'] = np.tile([dict(hairA=[1., 0, 0], hairB=[0, 1., 0], Bun_L=[1., 0, 1.], Bun_R=[0, 1., 1.], Crown=[1., 1., 0], Head=[1., 1., 1.]).get(k, [1., 1., 1.] if k[:4] == 'Face' else [0, 0, 1.])], (len(p['v']), 1))
for k, p in P.items():
    m = bpy.data.meshes.new(k); m.from_pydata((p['v'] * .01).tolist(), [], np.asarray(p['f']).tolist()); o = bpy.data.objects.new(k, m); S.collection.objects.link(o); m.polygons.foreach_set('use_smooth', [True] * len(m.polygons)); key = p.get('img', 'col')
    if 'img' in p: u = m.uv_layers.new(name='UV'); u.data.foreach_set('uv', np.asarray(p['uv']).astype('f').ravel())
    else: c = m.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); c.data.foreach_set('color', np.c_[p['c'], np.ones(len(p['c']))].astype('f').ravel())
    if key not in MT: MT[key] = mat(key, p.get('img'))
    m.materials.append(MT[key])
    if p.get('keys'):
        o.shape_key_add(name='Basis')
        for n, x in p['keys'].items(): q = o.shape_key_add(name=n); q.data.foreach_set('co', (x * .01).astype('f').ravel()); q.value = K.get(n, 0)
S.render.engine = 'CYCLES'; C = S.cycles; C.device = 'CPU'; C.samples = 6 if not G else 16; C.use_denoising = False; C.max_bounces = 0 if not G else 1; S.render.threads_mode = 'FIXED'; S.render.threads = 10; S.view_settings.view_transform = 'Standard'; S.render.film_transparent = not G; S.render.use_persistent_data = True; S.world = bpy.data.worlds.new('w'); S.world.color = (.4, .4, .42)
if G: l = bpy.data.objects.new('s', bpy.data.lights.new('s', 'SUN')); l.data.energy = 2.5; l.rotation_euler = (.8, .2, -.5); S.collection.objects.link(l)
c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(c); S.camera = c; c.data.type = 'ORTHO'; c.data.clip_end = 1000; F = [float(x) for x in a[2].split(',')]; W, Hh = [int(x) for x in a[3].split('x')]; S.render.resolution_x, S.render.resolution_y = W, Hh; c.data.ortho_scale = F[2] * .01 * max(W, Hh) / max(W, Hh)
if len(a) > 4 and a[4] != '-': bpy.ops.wm.save_as_mainfile(filepath=a[4])
for t in a[1].split(','): r = math.radians(float(t)); ctr = Vector((F[0] * .01 if t in ('0', '180') else 0, .3, F[1] * .01)); c.location = ctr + Vector((math.sin(r), -math.cos(r), 0)) * 40; c.rotation_euler = (math.pi / 2, 0, r); S.render.filepath = f'{a[0]}_{t}.png'; bpy.ops.render.render(write_still=True)
