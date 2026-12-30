import bpy,sys
for o in bpy.data.objects:
    if 'oot' in o.name or 'eflect' in o.name: print('NAME',ascii(o.name),o.type,o.data and ascii(o.data.name),o.parent and o.parent.name,o.instance_type,[m.type for m in o.modifiers])
