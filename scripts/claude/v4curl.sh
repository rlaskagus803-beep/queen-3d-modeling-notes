cd /d/ai-tools/queen-local3d-1229; "/c/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b --factory-startup -noaudio -P scripts/pasm_view.py -- work/p/_a1.png cg 900 0,0,0,0,-215,220 50,5,62,0,-225,160 90,0,62,-20,-225,160 -40,5,-62,0,-225,160 2>&1 | grep -iE "error|line"
/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe -B -c "
from PIL import Image
a=Image.open('ref/queen_original.png').convert('RGB'); S=Image.new('RGB',(4500,1800)); S.paste(Image.open('work/p/_a1.png').convert('RGB'),(0,0)); S.paste(a.crop((313,105,533,325)).resize((900,900),3),(3600,0)); S.save('work/p/_x.png')"
