"""묶음(pkl)이나 GLB를 여러 방향에서 빠르게 찍는다. blender -b --factory-startup -P see.py -- 입력 출력머리 "방위:높이:cx:cz:크기,.." color|gray [부품,부품] [가로x세로]
좌표는 원화 픽셀. 회색은 표면 굴곡을 보기 위한 것"""
import bpy, sys, math, pickle, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; bpy.ops.wm.read_factory_settings(use_empty=True); C = bpy.context.scene; only = a[4].split(',') if len(a) > 4 and a[4] != '-' else None; W, H = map(int, (a[5] if len(a) > 5 else '800x800').split('x')); R = 'D:/ai-tools/queen-local3d-1229/'
if a[0].endswith('.pkl'):
    P = pickle.load(open(a[0], 'rb'))
    for k, p in P.items():
        if only and not any(k.startswith(o) for o in only): continue
        m = bpy.data.meshes.new(k); m.from_pydata(p['v'].tolist(), [], np.asarray(p['f']).tolist()); o = bpy.data.objects.new(k, m); C.collection.objects.link(o); m.polygons.foreach_set('use_smooth', [True] * len(m.polygons)); M = bpy.data.materials.new(k); M.use_nodes = True; m.materials.append(M)
        if p.get('nr') is not None: m.normals_split_custom_set_from_vertices(p['nr'].tolist())
        if p.get('img'):
            m.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(p['uv'], 'f4').ravel()); im = p['img']; im = bpy.data.images.load(im if ':' in im else R + 'work/p/' + im, check_existing=True); t = M.node_tree.nodes.new('ShaderNodeTexImage'); t.image = im; M.node_tree.nodes.active = t; b = next(n for n in M.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); M.node_tree.links.new(t.outputs[0], b.inputs[0])
        else: m.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.c_[np.asarray(p['c'])[:, :3], np.ones(len(p['v']))].astype('f4').ravel())
sc = C.render; sc.engine = 'CYCLES'; C.cycles.device = 'CPU'; C.cycles.samples = 6; C.cycles.use_denoising = False; C.cycles.max_bounces = 0 if a[3] == 'color' else 1; C.view_settings.view_transform = 'Standard'; sc.film_transparent = True; sc.resolution_x, sc.resolution_y = W, H
for M in bpy.data.materials:
    T = M.node_tree; img = next((n.image for n in T.nodes if n.type == 'TEX_IMAGE'), None); T.nodes.clear(); o = T.nodes.new('ShaderNodeOutputMaterial')
    if a[3] == 'gray': b = T.nodes.new('ShaderNodeBsdfDiffuse'); b.inputs[0].default_value = (.5, .49, .52, 1); T.links.new(b.outputs[0], o.inputs[0]); continue
    e = T.nodes.new('ShaderNodeEmission'); T.links.new(e.outputs[0], o.inputs[0]); t = T.nodes.new('ShaderNodeTexImage' if img else 'ShaderNodeVertexColor')
    if img: t.image = img
    else: t.layer_name = 'Col'
    T.links.new(t.outputs[0], e.inputs[0])
if a[3] == 'gray':
    w = bpy.data.worlds.new('w'); C.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.32, .32, .35, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 1; L = bpy.data.lights.new('s', 'SUN'); L.energy = 3.2; L.use_shadow = False; lo = bpy.data.objects.new('s', L); C.collection.objects.link(lo)
c = bpy.data.cameras.new('c'); c.type = 'ORTHO'; c.clip_end = 1e5; co = bpy.data.objects.new('c', c); C.collection.objects.link(co); C.camera = co
for i, g in enumerate(a[2].split(',')):
    az, el, cx, cz, sz = map(float, g.split(':')); t, e = math.radians(az), math.radians(el); d = Vector((math.sin(t) * math.cos(e), -math.cos(t) * math.cos(e), math.sin(e))); q = (-d).to_track_quat('-Z', 'Y'); r = q @ Vector((1, 0, 0)); co.rotation_mode = 'QUATERNION'; co.rotation_quaternion = q; co.location = Vector((0, 40, cz)) + r * cx + d * 3000; c.ortho_scale = sz * max(W, H) / H
    if a[3] == 'gray': lo.rotation_mode = 'QUATERNION'; lo.rotation_quaternion = (-(d + r * -.55 + (q @ Vector((0, 1, 0))) * .6)).to_track_quat('-Z', 'Y')
    sc.filepath = f'{a[1]}_{i}.png'; bpy.ops.render.render(write_still=True)
