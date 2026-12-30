"""다 만든 왕비님을 GLB와 .blend로 내보낸다. blender -b --factory-startup -P out.py -- 출력이름(확장자 없이)"""
import bpy, sys, math, pickle, numpy as np
R = 'D:/ai-tools/queen-local3d-1229/'; nm = sys.argv[sys.argv.index('--') + 1]; bpy.ops.wm.read_factory_settings(use_empty=True); P = pickle.load(open(R + 'work/p/queen2.pkl', 'rb')); s = 1.7 / 1216; z0 = min(p['v'][:, 2].min() for p in P.values()); col = bpy.data.collections.new('왕비님'); bpy.context.scene.collection.children.link(col); root = bpy.data.objects.new('Queen', None); col.objects.link(root); n = 0
def mat(k, img=None):
    m = bpy.data.materials.new(k); m.use_nodes = True; T = m.node_tree; T.nodes.clear(); o = T.nodes.new('ShaderNodeOutputMaterial'); e = T.nodes.new('ShaderNodeBackground'); T.links.new(e.outputs[0], o.inputs[0]); m.use_backface_culling = False
    if img: t = T.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(R + 'work/p/' + img, check_existing=True)
    else: t = T.nodes.new('ShaderNodeVertexColor'); t.layer_name = 'Col'
    T.links.new(t.outputs[0], e.inputs[0]); return m
sh = mat('Q_vcol')
for k, p in P.items():
    f = np.asarray(p['f']); us, iv = np.unique(f, return_inverse=True); tr = lambda v: (v[us] * s - np.array([0, 0, z0 * s])).astype('f4'); m = bpy.data.meshes.new(k); v = tr(p['v']); m.from_pydata(v.tolist(), [], iv.reshape(-1, 3).tolist()); o = bpy.data.objects.new(k, m); col.objects.link(o); o.parent = root; m.polygons.foreach_set('use_smooth', [True] * len(m.polygons)); n += len(f)
    if p.get('img'): u = m.uv_layers.new(name='UVMap'); u.data.foreach_set('uv', np.asarray(p['uv'], 'f4').ravel()); m.materials.append(mat('Q_' + k, p['img']))
    else: c = m.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); q = np.c_[np.asarray(p['c'])[us, :3], np.ones(len(us))].astype('f4'); c.data.foreach_set('color', q.ravel()); m.materials.append(sh)
    m.validate(clean_customdata=False)
    if p.get('keys'):
        o.shape_key_add(name='Basis')
        for a, x in p['keys'].items():
            if np.abs(x - p['v']).max() < 1e-4: continue
            y = o.shape_key_add(name=a); y.data.foreach_set('co', tr(x).ravel()); y.value = 0
import time; T0 = time.time(); SC = bpy.context.scene; SC.render.engine = 'CYCLES'; SC.cycles.device = 'CPU'; SC.cycles.samples = 1; SC.cycles.max_bounces = 0; SC.render.bake.margin = 6
def bake(names, img, size, ang):
    # 꼭짓점 색을 그림 한 장으로 굽는다(다른 프로그램에서도 색이 보이게)
    bpy.ops.object.select_all(action='DESELECT'); O = [bpy.data.objects[k] for k in names]
    for o in O: o.select_set(True); o.data.uv_layers.new(name='UVMap') if not o.data.uv_layers else None
    bpy.context.view_layer.objects.active = O[0]; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(ang), island_margin=2.5 / size, area_weight=0., scale_to_bounds=False); bpy.ops.object.mode_set(mode='OBJECT'); I = bpy.data.images.new(img, size, size); m = sh.copy(); m.name = 'Q_' + img; t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = I; m.node_tree.nodes.active = t
    e = next(x for x in m.node_tree.nodes if x.type == 'BACKGROUND'); em = m.node_tree.nodes.new('ShaderNodeEmission'); vc = next(x for x in m.node_tree.nodes if x.type == 'VERTEX_COLOR'); ou = next(x for x in m.node_tree.nodes if x.type == 'OUTPUT_MATERIAL'); m.node_tree.links.new(vc.outputs[0], em.inputs[0]); m.node_tree.links.new(em.outputs[0], ou.inputs[0])
    for o in O: o.data.materials[0] = m
    bpy.ops.object.bake(type='EMIT', margin=6, use_clear=True); I.filepath_raw = R + 'work/p/out_' + img + '.png'; I.file_format = 'PNG'; I.save(); m.node_tree.nodes.remove(em); m.node_tree.nodes.remove(vc); m.node_tree.links.new(t.outputs[0], e.inputs[0]); m.node_tree.links.new(e.outputs[0], ou.inputs[0])
    for o in O: o.data.color_attributes.remove(o.data.color_attributes['Col'])
    print('구움', img, len(O), round(time.time() - T0, 1), '초')
bake(['Head'], 'head', 4096, 60); bake([k for k in P if k[:4] == 'Face'], 'face', 2048, 66); bake([k for k in P if not P[k].get('img') and k != 'Head' and k[:4] != 'Face'], 'extra', 2048, 66)
print('면', n, '부품', len(P)); bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=R + 'out/' + nm + '.blend', compress=True)
bpy.ops.export_scene.gltf(filepath=R + 'out/' + nm + '.glb', export_format='GLB', export_image_format='JPEG', export_image_quality=94, export_morph_normal=False, export_vertex_color='MATERIAL', export_animations=False, export_apply=False)
