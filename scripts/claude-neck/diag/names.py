import bpy
for o in bpy.data.objects:
    if 'oot' in o.name or 'eflect' in o.name: print('NAME',ascii(o.name),o.type,o.data and ascii(o.data.name),o.parent and o.parent.name,[m.type for m in o.modifiers],[round(x,4) for r in o.matrix_world for x in r])
