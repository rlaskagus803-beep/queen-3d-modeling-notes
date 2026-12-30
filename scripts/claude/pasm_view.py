"""조립한 것을 찍는다. blender -b --factory-startup -P pasm_view.py -- 출력.png 모드(c색|g회색) 칸크기 카메라... ; 카메라 = 방위각,높낮이각,가운데x,y,z,보이는크기  [--only a,b] [--no a,b]"""
import bpy, sys, math, pickle, numpy as np; from mathutils import Vector, Euler
R = 'D:/ai-tools/queen-local3d-1229/'; a = sys.argv[sys.argv.index('--') + 1:]; on = a[a.index('--only') + 1].split(',') if '--only' in a else None; no = a[a.index('--no') + 1].split(',') if '--no' in a else []; a = [x for i, x in enumerate(a) if not x.startswith('--') and not (i and a[i - 1].startswith('--'))]; out, mode, K = a[0], a[1], int(a[2]); cams = [list(map(float, x.split(','))) for x in a[3:]]
bpy.ops.wm.read_factory_settings(use_empty=True); O = pickle.load(open(R + 'work/f/asm.pkl', 'rb')); S = bpy.context.scene; MT = {}; k_ = .01
for n, p in O.items():
    if (on and not any(n.startswith(x) for x in on)) or any(n.startswith(x) for x in no): continue
    m = bpy.data.meshes.new(n); m.from_pydata((np.asarray(p['v']) * k_).tolist(), [], np.asarray(p['f']).tolist()); o = bpy.data.objects.new(n, m); S.collection.objects.link(o); m.uv_layers.new(name='UVMap').data.foreach_set('uv', np.asarray(p['uv'], 'f4').ravel()); m.polygons.foreach_set('use_smooth', [True] * len(m.polygons))
    if p.get('nr') is not None: m.normals_split_custom_set_from_vertices(np.asarray(p['nr']).tolist())
    if p['img'] not in MT: t = bpy.data.materials.new('t'); t.use_nodes = True; T = t.node_tree; T.nodes.clear(); i = T.nodes.new('ShaderNodeTexImage'); i.image = bpy.data.images.load(R + p['img']); e = T.nodes.new('ShaderNodeEmission'); q = T.nodes.new('ShaderNodeOutputMaterial'); T.links.new(i.outputs[0], e.inputs[0]); T.links.new(e.outputs[0], q.inputs[0]); T.nodes.active = i; MT[p['img']] = t
    m.materials.append(MT[p['img']])
S.render.engine = 'BLENDER_WORKBENCH'; h = S.display.shading; S.render.film_transparent = True; S.display.render_aa = '8'; S.view_settings.view_transform = 'Standard'; c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); S.collection.objects.link(c); S.camera = c; c.data.type = 'ORTHO'; c.data.clip_end = 900; rows = []
for md in mode:
    if md == 'c': h.light = 'FLAT'; h.color_type = 'TEXTURE'
    else: h.light = 'STUDIO'; h.color_type = 'SINGLE'; h.single_color = (.72, .7, .7); h.show_cavity = True; h.cavity_type = 'BOTH'
    ims = []
    for az, el, x, y, z, s in cams:
        E_ = Euler((math.radians(90 - el), 0, math.radians(az))); c.rotation_euler = E_; c.location = Vector((x * k_, y * k_, z * k_)) + E_.to_matrix() @ Vector((0, 0, 100)); c.data.ortho_scale = s * k_; W = int(K * .8) if s > 700 else K; S.render.resolution_x = W; S.render.resolution_y = K; c.data.sensor_fit = 'VERTICAL'; S.render.filepath = R + 'work/f/_a.png'; bpy.ops.render.render(write_still=True); g = bpy.data.images.load(R + 'work/f/_a.png', check_existing=False); p = np.empty(W * K * 4, 'f4'); g.pixels.foreach_get(p); p = p.reshape(K, W, 4)[::-1]; ims.append(p[..., :3] * p[..., 3:] + (1 - p[..., 3:]) * np.array([.62, .62, .65]))
    rows.append(np.hstack(ims))
I = np.vstack(rows); g = bpy.data.images.new('o', I.shape[1], I.shape[0]); g.pixels.foreach_set(np.dstack([I, np.ones(I.shape[:2])])[::-1].astype('f4').ravel()); g.filepath_raw = R + out; g.file_format = 'PNG'; g.save()
