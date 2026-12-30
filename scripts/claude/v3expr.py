"""GLB를 다시 열어 표정마다 얼굴을 찍는다. blender -b --factory-startup -P v3expr.py -- 입력.glb 출력머리"""
import bpy, sys, math; from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=a[0]); C = bpy.context.scene; C.render.engine = 'CYCLES'; C.cycles.samples = 8; C.cycles.device = 'CPU'; C.cycles.use_denoising = False; C.cycles.max_bounces = 0; C.view_settings.view_transform = 'Standard'; C.render.film_transparent = True; C.render.resolution_x = C.render.resolution_y = 520
for m in bpy.data.materials:
    if not m.node_tree: continue
    T = m.node_tree; i = next((n.image for n in T.nodes if n.type == 'TEX_IMAGE'), None); T.nodes.clear(); o = T.nodes.new('ShaderNodeOutputMaterial'); e = T.nodes.new('ShaderNodeEmission'); t = T.nodes.new('ShaderNodeTexImage'); t.image = i; T.links.new(t.outputs[0], e.inputs[0]); T.links.new(e.outputs[0], o.inputs[0])
h = next(o for o in bpy.data.objects if o.name.startswith('Head')); W = [h.matrix_world @ v.co for v in h.data.vertices]; F = [w for w in W if w.y < sum(q.y for q in W) / len(W)]; cz = (max(w.z for w in W) + min(w.z for w in W)) / 2; sz = (max(w.z for w in W) - min(w.z for w in W)); c = bpy.data.cameras.new('c'); c.type = 'ORTHO'; c.ortho_scale = sz * 1.0; k = bpy.data.objects.new('c', c); C.collection.objects.link(k); C.camera = k; k.location = (0, -5, cz - sz * .08); k.rotation_euler = (math.radians(90), 0, 0)
S = [('기본', {}), ('눈 감기', dict(blink_L=1, blink_R=1)), ('윙크', dict(blink_L=1)), ('입 벌리기', dict(mouth_open=1)), ('작은 입', dict(mouth_small=1)), ('눈썹 올리기', dict(brow_up_L=1, brow_up_R=1)), ('눈썹 내리기', dict(brow_down_L=1, brow_down_R=1)), ('왼쪽 보기', dict(look_left=1)), ('위 보기', dict(look_up=1)), ('놀람', dict(mouth_open=.7, brow_up_L=1, brow_up_R=1))]
for i, (n, q) in enumerate(S):
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.data.shape_keys:
            for b in o.data.shape_keys.key_blocks[1:]: b.value = q.get(b.name, 0)
    C.render.filepath = f'{a[1]}_{i}.png'; bpy.ops.render.render(write_still=True)
