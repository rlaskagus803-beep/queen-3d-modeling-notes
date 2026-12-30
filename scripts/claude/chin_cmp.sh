cd /d/ai-tools/queen-local3d-1229; B="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"
"$B" -b --factory-startup -noaudio -P scripts/pasm_view.py -- work/p/_a1.png cg 900 0,0,-4,0,-170,150 --only ${1:-Head,Face_,Neck,Top} 2>&1 | grep -iE "error|line"
"$B" -b --factory-startup -noaudio -P scripts/pasm_view.py -- work/p/_a2.png cg 900 40,0,-4,0,-170,150 90,0,0,-20,-170,150 0,-25,-4,0,-170,150 --only ${1:-Head,Face_,Neck,Top} 2>&1 | grep -iE "error|line"
/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe -B -c "
from PIL import Image
r=Image.open('ref/queen_original.png').convert('RGB').crop((int(418.6-75),95,int(418.6+75),245)).resize((900,900),3)
a=Image.open('work/p/_a1.png').convert('RGB'); b=Image.open('work/p/_a2.png').convert('RGB'); S=Image.new('RGB',(900+900+2700,1800)); S.paste(r,(0,0)); S.paste(Image.blend(r,a.crop((0,0,900,900)),.5),(0,900)); S.paste(a,(900,0)); S.paste(b,(1800,0)); S.save('work/p/_x.png')"
