cd /d/ai-tools/queen-local3d-1229; B="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"
"$B" -b --factory-startup -noaudio -P scripts/pasm_view.py -- work/p/_a1.png c 640 0,0,245,0,-580,150 60,0,245,0,-580,150 120,0,245,0,-580,150 180,0,245,0,-580,150 -60,0,245,0,-580,150 0,60,245,0,-580,150 0,-60,245,0,-580,150 --only Hands,Sleeve,Buttons 2>&1 | grep -iE "error|line"
"$B" -b --factory-startup -noaudio -P scripts/pasm_view.py -- work/p/_a2.png c 640 0,0,-255,0,-580,150 60,0,-255,0,-580,150 120,0,-255,0,-580,150 180,0,-255,0,-580,150 -60,0,-255,0,-580,150 0,60,-255,0,-580,150 0,-60,-255,0,-580,150 --only Hands,Sleeve,Buttons 2>&1 | grep -iE "error|line"
/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe -B -c "
from PIL import Image
a,b,c=[Image.open(f'work/p/{i}.png').convert('RGB') for i in('_a1','_a2','_b')]; S=Image.new('RGB',(a.width,1980)); S.paste(c,(0,0)); S.paste(a,(0,700)); S.paste(b,(0,1340)); S.save('work/p/_x.png')"
