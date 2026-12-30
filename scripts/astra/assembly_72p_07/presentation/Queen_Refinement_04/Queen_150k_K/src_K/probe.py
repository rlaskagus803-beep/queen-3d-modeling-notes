import bpy,numpy as np
O=bpy.data.objects
for key in ['Continuous throat','upper','skirt','Waist overlap','head','Boot shaft and tread']:
 o=O[key];v=np.array([i.co[:] for i in o.data.vertices])*1216/1.7+[414.6,0,-1215]
 print(key,v.min(0),v.max(0),o.data.has_custom_normals)
 if key in ['skirt','upper','Waist overlap']:
  print([(h,round(w.min(),2)) for h in range(454,550,5) if len(w:=v[(abs(v[:,0]-415)<22)&(abs(v[:,2]+h)<4),1])])
 if o.data.color_attributes:
  a=o.data.color_attributes[0];print(a.domain,np.percentile([i.color[:] for i in a.data],[10,50,90],axis=0))
print([d.type for d in bpy.context.preferences.addons['cycles'].preferences.devices])
