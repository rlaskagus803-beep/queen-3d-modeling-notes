"""내보낸 GLB를 다시 불러와 같은 구도로 찍는다. blender -b --factory-startup -P cmp.py -- 파일 출력머리 뒤집기(0/1) [그림들: 이름:방향:cx:cz:크기:가로x세로,..] (크기와 자리는 키를 1216으로 본 픽셀)"""
import bpy, sys, math, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; bpy.ops.import_scene.gltf(filepath=a[0]); M = [o for o in S.objects if o.type == 'MESH' and not o.name.startswith('Icosphere')]
for m in bpy.data.materials:
    if not m.use_nodes: continue
    T = m.node_tree; im = None
    b = next((n for n in T.nodes if n.type in ('BSDF_PRINCIPLED', 'BACKGROUND', 'EMISSION')), None)
    if b is not None and b.inputs[0].links:
        x = b.inputs[0].links[0].from_node
        while x is not None and x.type != 'TEX_IMAGE': x = next((l.from_node for i in x.inputs for l in i.links if l.from_node.type in ('TEX_IMAGE', 'MIX', 'SEPARATE_COLOR')), None)
        im = x.image if x else None
    if im is None: im = next((n.image for n in T.nodes if n.type == 'TEX_IMAGE'), None)
    vc = next((n.layer_name for n in T.nodes if n.type == 'VERTEX_COLOR'), None); bc = tuple(b.inputs[0].default_value) if b is not None else (1, 1, 1, 1); T.nodes.clear(); o = T.nodes.new('ShaderNodeOutputMaterial'); e = T.nodes.new('ShaderNodeEmission'); out = e.outputs[0]
    if im: t = T.nodes.new('ShaderNodeTexImage'); t.image = im; T.links.new(t.outputs[0], e.inputs[0])
    elif vc is not None: t = T.nodes.new('ShaderNodeVertexColor'); t.layer_name = vc; T.links.new(t.outputs[0], e.inputs[0])
    else: e.inputs[0].default_value = bc
    if im and im.channels == 4 and im.depth == 32: tr = T.nodes.new('ShaderNodeBsdfTransparent'); mx = T.nodes.new('ShaderNodeMixShader'); T.links.new(t.outputs[1], mx.inputs[0]); T.links.new(tr.outputs[0], mx.inputs[1]); T.links.new(out, mx.inputs[2]); out = mx.outputs[0]
    T.links.new(out, o.inputs[0])
dg = bpy.context.evaluated_depsgraph_get(); Q = []; nf = 0
for o in M: e = o.evaluated_get(dg).to_mesh(); v = np.empty(len(e.vertices) * 3); e.vertices.foreach_get('co', v); w = np.array(o.matrix_world); v = v.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]; Q.append(v); e.calc_loop_triangles(); nf += len(e.loop_triangles)
Q = np.vstack(Q); lo, hi = Q.min(0), Q.max(0); H = hi[2] - lo[2]; px = H / 1206; cx = np.median(Q[:, 0]) if len(a) < 5 else float(a[4]); print('키', H, '면', nf, '범위', lo.round(3), hi.round(3), '가운데', cx)
cy = float((lo[1] + hi[1]) / 2); S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = 8; S.cycles.use_denoising = False; S.cycles.max_bounces = 0; S.cycles.transparent_max_bounces = 16; S.view_settings.view_transform = 'Standard'; S.render.film_transparent = True; c = bpy.data.cameras.new('c'); c.type = 'ORTHO'; c.clip_end = 100 * H; co = bpy.data.objects.new('c', c); S.collection.objects.link(co); S.camera = co; fl = int(a[2])
for g in a[3].split(','):
    n, d, x, z, sz, wh = g.split(':'); W, h = map(int, wh.split('x')); t = math.radians(float(d) + 180 * fl); S.render.resolution_x, S.render.resolution_y = W, h; c.ortho_scale = float(sz) * px * max(W / h, 1) if W < h else float(sz) * px * (W / h); c.ortho_scale = float(sz) * px * max(W, h) / h
    dv = Vector((math.sin(t), -math.cos(t), 0)); rt = Vector((math.cos(t), math.sin(t), 0)); ct = Vector((cx, cy, hi[2] - float(z) * px)) + rt * float(x) * px; co.location = ct + dv * 10 * H; co.rotation_euler = (math.pi / 2, 0, t); S.render.filepath = a[1] + '_' + n + '.png'; bpy.ops.render.render(write_still=True)
