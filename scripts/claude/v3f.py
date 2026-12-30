"""줄인 부품과 새 그림을 조립해 .blend와 GLB로 내보낸다. blender -b --factory-startup -P v3f.py -- 출력이름"""
import bpy, sys, json, pickle, numpy as np
R = 'D:/ai-tools/queen-local3d-1229/'; nm = sys.argv[sys.argv.index('--') + 1]; bpy.ops.wm.read_factory_settings(use_empty=True); Q = pickle.load(open(R + 'work/p/queen2.pkl', 'rb')); s = 1.7 / 1216; z0 = min(p['v'][:, 2].min() for p in Q.values()); col = bpy.data.collections.new('왕비님'); bpy.context.scene.collection.children.link(col); root = bpy.data.objects.new('Queen', None); col.objects.link(root); n = 0; tr = lambda v: (v * s - np.array([0, 0, z0 * s])).astype('f4'); NAME = dict(body='몸', torso='상체', hair='머리카락', head='얼굴', face='눈코입', extra='왕관'); PK = {}
mid = json.load(open(R + 'scripts/asm_par.json'))['bun']['mid']
for a in ('head', 'face', 'hair', 'torso', 'body', 'extra'):
    P = pickle.load(open(R + f'work/v3/{a}.pkl', 'rb')); m = bpy.data.materials.new('Q_' + a); m.use_nodes = True; T = m.node_tree; T.nodes.clear(); o = T.nodes.new('ShaderNodeOutputMaterial'); e = T.nodes.new('ShaderNodeBackground'); T.links.new(e.outputs[0], o.inputs[0]); t = T.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(R + f'work/v3/t_{a}.png'); T.links.new(t.outputs[0], e.inputs[0]); m.use_backface_culling = False
    if 'Bun_L' in P: b = P['Bun_L']; P['Bun_R'] = dict(v=np.c_[2 * mid - b['v'][:, 0], b['v'][:, 1:]], f=b['f'][:, ::-1], uv=b['uv'][:, ::-1], nr=b['nr'] * [-1, 1, 1], keys={})
    for k, p in P.items():
        if 'Crease' in k: p['v'] = p['v'] - np.array([0, .5, 0])  # 쌍꺼풀 선이 눈꺼풀에 파묻혀 끊겨 보이지 않게
        q = bpy.data.meshes.new(k); q.from_pydata(tr(p['v']).tolist(), [], p['f'].tolist()); o = bpy.data.objects.new(k, q); col.objects.link(o); o.parent = root; q.polygons.foreach_set('use_smooth', [True] * len(q.polygons)); q.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(p['uv'], 'f4').ravel()); q.materials.append(m); n += len(p['f']); PK[k] = dict(v=p['v'], f=p['f'], uv=p['uv'], img=R + f'work/v3/t_{a}.png', keys={x: p['v'] + d for x, d in p['keys'].items()}, nr=p.get('nr'))
        if 'nr' in p: q.normals_split_custom_set_from_vertices(p['nr'].tolist())
        if p['keys']:
            o.shape_key_add(name='Basis')
            for x, d in p['keys'].items(): y = o.shape_key_add(name=x); y.data.foreach_set('co', tr(p['v'] + d).ravel()); y.value = 0
pickle.dump(PK, open(R + 'work/v3/lo.pkl', 'wb')); print('면', n, '부품', len(PK)); bpy.ops.file.pack_all()
if nm != '-':
    bpy.ops.wm.save_as_mainfile(filepath=R + 'out/' + nm + '.blend', compress=True); bpy.ops.export_scene.gltf(filepath=R + 'out/' + nm + '.glb', export_format='GLB', export_image_format='JPEG', export_image_quality=94, export_morph_normal=False, export_animations=False, export_apply=False)
