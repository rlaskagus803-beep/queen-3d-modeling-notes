"""blender -b -P render.py -- <glb> <out dir> [view,view]
Same camera, light and colour settings as Queen_Refinement_04/src/inspect_I.py."""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *
import bpy
from mathutils import Vector
args = sys.argv[sys.argv.index('--') + 1:]
glb, dst = Path(args[0]), Path(args[1])
dst.mkdir(parents=True)
views = {
    'neck_0': (0, 0, [422, -13, -227], .179),
    'neck_35': (35, 0, [422, -13, -227], .179),
    'neck_-35': (-35, 0, [422, -13, -227], .179),
    'neck_90': (90, 0, [422, -13, -226], .179),
    'neck_above': (0, 28, [422, -13, -232], .179),
    'neck_below': (0, -30, [422, -13, -232], .179),
    'neck_-90': (-90, 0, [422, -13, -226], .179),
    'neck_-70': (-70, 0, [422, -13, -226], .179),
    'boot_0': (0, 0, [414.6, -48, -970], .32),
    'boot_35': (35, 18, [414.6, -48, -970], .32),
    'boot_top': (0, 55, [414.6, -48, -965], .32),
    'full_0': (0, 0, [414.6, 0, -607], 1.80),
    'full_35': (35, 0, [414.6, 0, -607], 1.80),
}
if len(args) > 2:
    views = {k: views[k] for k in args[2].split(',')}
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(glb))
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 24
scene.cycles.max_bounces = 4
scene.cycles.use_denoising = True
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.film_transparent = True
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.refresh_devices()
for dev in prefs.devices:
    dev.use = dev.type == 'OPTIX'
scene.cycles.device = 'GPU'


def look(agx):
    scene.view_settings.view_transform = 'AgX' if agx else 'Standard'
    scene.view_settings.look = 'AgX - Medium High Contrast' if agx else 'None'
    scene.view_settings.exposure = -.24 if agx else 0


world = bpy.data.worlds.new('Slate studio')
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
bg.inputs[0].default_value = (.43, .48, .65, 1)
bg.inputs[1].default_value = .50
scene.world = world


def area(name, xyz, power, width, tone, target=(0, 0, 1.12)):
    d = bpy.data.lights.new(name, 'AREA')
    d.shape = 'DISK'
    d.energy, d.size, d.color = power, width, tone
    ob = bpy.data.objects.new(name, d)
    scene.collection.objects.link(ob)
    ob.location = xyz
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat('-Z', 'Y').to_euler()


area('Key', (-1.7, -2.4, 3.0), 105, 2.1, (1, .82, .69))
area('Fill', (1.8, -1.8, 1.9), 64, 2.4, (.77, .85, 1))
area('Rim', (1.1, 1.4, 2.25), 135, 1.5, (1, .67, .55))
area('Hair light', (-.8, .7, 2.6), 48, 1.25, (1, .92, .89), (0, 0, 1.45))
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
scene.collection.objects.link(cam)
scene.camera = cam
cam.data.type = 'ORTHO'
cam.data.clip_end = 1000


def run(mode):
    for k, (deg, pitch, loc, zoom) in views.items():
        a, el = math.radians(deg), math.radians(pitch)
        t = Vector(locate(loc))
        cam.location = t + Vector((4 * math.sin(a) * math.cos(el), -4 * math.cos(a) * math.cos(el), 4 * math.sin(el)))
        cam.rotation_euler = (t - cam.location).to_track_quat('-Z', 'Y').to_euler()
        cam.data.ortho_scale = zoom
        full = k.startswith('full')
        scene.render.resolution_x = 832 if full else 758
        scene.render.resolution_y = 1216 if full else 758
        scene.render.filepath = str(dst / (k + '_' + mode + '.png'))
        bpy.ops.render.render(write_still=True)


look(True)
run('lit')
look(False)
for m in bpy.data.materials:
    nt = m.node_tree
    bs = nt and next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if not bs:
        continue
    src = bs.inputs['Base Color']
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    e = nt.nodes.new('ShaderNodeEmission')
    if src.is_linked:
        nt.links.new(src.links[0].from_socket, e.inputs['Color'])
    else:
        e.inputs['Color'].default_value = src.default_value
    nt.links.new(e.outputs[0], out.inputs['Surface'])
run('flat')
look(True)
m = bpy.data.materials.new('clay')
m.use_nodes = True
bs = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
bs.inputs['Base Color'].default_value = (.56, .52, .5, 1)
bs.inputs['Roughness'].default_value = .80
for ob in scene.objects:
    if ob.type == 'MESH':
        if not ob.data.materials:
            ob.data.materials.append(m)
        for s in ob.material_slots:
            s.material = m
d = bpy.data.lights.new('Inspection bounce', 'AREA')
d.energy, d.size = 60, 1.5
ob = bpy.data.objects.new('Inspection bounce', d)
scene.collection.objects.link(ob)
ob.location = (.34, -1.15, -1.1)
ob.rotation_euler = (Vector((0, 0, .48)) - ob.location).to_track_quat('-Z', 'Y').to_euler()
run('clay')
print('DONE')
