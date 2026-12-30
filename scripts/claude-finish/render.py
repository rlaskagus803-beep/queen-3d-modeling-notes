"""blender -b -P render.py -- <glb> <out dir> <modes> [views]
modes: flat (texture colour, no light), lit (same lights as inspect_I.py), clay.
Every material is rebuilt from its colour image, so lit and unlit GLB files are compared the same way."""
import bpy, sys, os
from math import sin, cos, radians
from pathlib import Path
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]
glb, dst, modes = a[0], Path(a[1]), a[2].split(',')
dst.mkdir(parents=True, exist_ok=True)
U = 1.7 / 1216
V = {'full_0': (0, 0, (414.6, 0, -607), 1.835), 'full_35': (35, 0, (414.6, 0, -607), 1.835),
     'full_90': (90, 0, (414.6, 0, -607), 1.835), 'full_180': (180, 0, (414.6, 0, -607), 1.835),
     'full_-35': (-35, 0, (414.6, 0, -607), 1.835),
     'face_0': (0, 0, (421, 0, -150), .30), 'face_35': (35, 0, (421, 0, -150), .30), 'face_90': (90, 0, (421, 0, -150), .30),
     'neck_0': (0, 0, (422, -13, -227), .179), 'neck_35': (35, 0, (422, -13, -227), .179),
     'neck_90': (90, 0, (422, -13, -226), .179), 'neck_below': (0, -30, (422, -13, -232), .179),
     'bust_0': (0, 0, (415, -60, -340), .42), 'bust_35': (35, 0, (415, -60, -340), .42),
     'waist_0': (0, 0, (414, -99, -496), .235), 'waist_25': (25, 0, (414, -99, -496), .235),
     'skirt_0': (0, 0, (414, -90, -640), .55), 'back_hair': (180, 0, (420, 60, -300), .85),
     'legs_0': (0, 0, (415, -40, -960), .40), 'legs_180': (180, 0, (415, 0, -350), .9),
     'under': (0, -73, (415, -61, -890), .478), 'top': (0, 60, (420, 0, -90), .32)}
names = a[3].split(',') if len(a) > 3 else list(V)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
s = bpy.context.scene
s.render.engine = 'CYCLES'
s.cycles.samples = 24
s.cycles.max_bounces = 4
s.cycles.use_denoising = True
s.render.film_transparent = True
s.render.image_settings.file_format = 'PNG'
s.render.image_settings.color_mode = 'RGBA'
pr = bpy.context.preferences.addons['cycles'].preferences
pr.compute_device_type = 'OPTIX'
pr.refresh_devices()
for d in pr.devices:
    d.use = d.type == 'OPTIX'
s.cycles.device = 'GPU'
s.render.use_persistent_data = True
w = bpy.data.worlds.new('w')
w.use_nodes = True
b = w.node_tree.nodes['Background']
b.inputs[0].default_value = (.43, .48, .65, 1)
b.inputs[1].default_value = .5
s.world = w


def area(p, e, size, col, t=(0, 0, 1.12)):
    l = bpy.data.lights.new('a', 'AREA')
    l.shape = 'DISK'
    l.energy, l.size, l.color = e, size, col
    o = bpy.data.objects.new('a', l)
    s.collection.objects.link(o)
    o.location = p
    o.rotation_euler = (Vector(t) - o.location).to_track_quat('-Z', 'Y').to_euler()


area((-1.7, -2.4, 3), 105, 2.1, (1, .82, .69))
area((1.8, -1.8, 1.9), 64, 2.4, (.77, .85, 1))
area((1.1, 1.4, 2.25), 135, 1.5, (1, .67, .55))
area((-.8, .7, 2.6), 48, 1.25, (1, .92, .89), (0, 0, 1.45))
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c'))
s.collection.objects.link(cam)
s.camera = cam
cam.data.type = 'ORTHO'
info = {}
for m in {x.material for o in s.objects if o.type == 'MESH' for x in o.material_slots if x.material}:
    n = m.node_tree.nodes
    t = next((x for x in n if x.type == 'TEX_IMAGE' and x.image), None)
    bs = next((x for x in n if x.type == 'BSDF_PRINCIPLED'), None)
    e = next((x for x in n if x.type in ('EMISSION', 'BACKGROUND')), None)
    c = (bs or e).inputs[0].default_value[:] if (bs or e) else (1, 1, 1, 1)
    info[m] = (t.image if t else None, c)


def setmode(mode):
    agx = mode != 'flat'
    s.view_settings.view_transform = 'AgX' if agx else 'Standard'
    s.view_settings.look = 'AgX - Medium High Contrast' if agx else 'None'
    s.view_settings.exposure = -.24 if agx else 0
    for m, (im, c) in info.items():
        nt = m.node_tree
        if mode == 'lit' and any(x.type == 'BSDF_PRINCIPLED' for x in nt.nodes):
            continue                                         # K keeps its own lit material
        nt.nodes.clear()
        o = nt.nodes.new('ShaderNodeOutputMaterial')
        if mode == 'lit':                                    # unlit file: same picture on a plain matte surface
            x = nt.nodes.new('ShaderNodeBsdfPrincipled')
            x.inputs['Roughness'].default_value = .6
            t = nt.nodes.new('ShaderNodeTexImage')
            t.image = im
            nt.links.new(t.outputs[0], x.inputs[0])
        elif mode == 'flat':
            x = nt.nodes.new('ShaderNodeEmission')
            x.inputs[0].default_value = c
            if im:
                t = nt.nodes.new('ShaderNodeTexImage')
                t.image = im
                nt.links.new(t.outputs[0], x.inputs[0])
        else:
            x = nt.nodes.new('ShaderNodeBsdfPrincipled')
            x.inputs[0].default_value = (.56, .52, .5, 1)
            x.inputs['Roughness'].default_value = .8
        nt.links.new(x.outputs[0], o.inputs[0])


for mode in modes:
    setmode(mode)
    s.cycles.samples = 12 if mode == 'flat' else 24
    for k in names:
        deg, pit, loc, z = V[k]
        t = Vector(((loc[0] - 414.6) * U, loc[1] * U, (loc[2] + 1215) * U))
        r, e = radians(deg), radians(pit)
        cam.location = t + Vector((4 * sin(r) * cos(e), -4 * cos(r) * cos(e), 4 * sin(e)))
        cam.rotation_euler = (t - cam.location).to_track_quat('-Z', 'Y').to_euler()
        cam.data.ortho_scale = z
        full = k.startswith('full')
        s.render.resolution_x, s.render.resolution_y = (1100, 1540) if full else (900, 900)
        s.render.filepath = str(dst / f'{k}_{mode}.png')
        bpy.ops.render.render(write_still=True)
print('DONE')
