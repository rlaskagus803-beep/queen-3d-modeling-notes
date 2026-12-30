import bpy, sys
R='D:/ai-tools/queen-local3d-1229/'; bpy.ops.wm.open_mainfile(filepath=R+'out/왕비님_Pixal3D_파츠판_v4.blend'); from mathutils import Euler, Vector; import math; S=bpy.context.scene
S.render.engine='BLENDER_WORKBENCH'; h=S.display.shading; h.light='FLAT'; h.color_type='TEXTURE'; S.view_settings.view_transform='Standard'; S.render.film_transparent=False; S.display.render_aa='8'
for m in bpy.data.materials:
    if m.node_tree: m.node_tree.nodes.active=[n for n in m.node_tree.nodes if n.type=='TEX_IMAGE'][0]
c=bpy.data.objects.new('c',bpy.data.cameras.new('c')); S.collection.objects.link(c); S.camera=c; c.data.type='ORTHO'; c.data.ortho_scale=.32; S.render.resolution_x=S.render.resolution_y=520
E=dict(기본={},눈감기=dict(blink_L=1,blink_R=1),입벌림=dict(mouth_open=1),윙크=dict(blink_L=1,mouth_small=1),옆보기=dict(look_left=1,brow_up_L=1,brow_up_R=1))
for i,(n,k) in enumerate(E.items()):
    for o in bpy.data.objects:
        if o.type=='MESH' and o.data.shape_keys:
            for b in o.data.shape_keys.key_blocks[1:]: b.value=k.get(b.name,0)
    a=0 if i<4 else 25; e=Euler((math.radians(90),0,math.radians(a))); c.rotation_euler=e; c.location=Vector((0,0,1.52))+e.to_matrix()@Vector((0,0,5)); S.render.filepath=R+f'work/f/_e{i}.png'; bpy.ops.render.render(write_still=True)
