"""blender -b -P same_shape.py -- <K blend> <new blend> : is every mesh identical in vertex positions and faces?"""
import bpy, sys, numpy as np
a = sys.argv[sys.argv.index('--') + 1:]
def grab(f):
    bpy.ops.wm.open_mainfile(filepath=f, load_ui=False)
    d = {}
    for o in bpy.context.scene.objects:
        if o.type == 'MESH':
            v = np.empty(len(o.data.vertices) * 3, 'f'); o.data.vertices.foreach_get('co', v)
            l = np.empty(len(o.data.loops), 'i'); o.data.loops.foreach_get('vertex_index', l)
            d[o.name] = (v, l, np.array(o.matrix_world))
    return d
x, y = grab(a[0]), grab(a[1])
print('SAME_SHAPE', x.keys() == y.keys() and all(all(np.array_equal(p, q) for p, q in zip(x[k], y[k])) for k in x), len(x))
