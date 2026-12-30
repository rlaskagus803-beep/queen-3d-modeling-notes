cd /d/ai-tools/queen-local3d-1229; "/c/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b --factory-startup -noaudio -P scripts/pasm_view.py -- work/p/_a1.png cg 800 0,0,100,30,-130,130 45,0,100,30,-130,130 90,0,100,36,-130,130 150,0,100,36,-130,130 0,0,-5,0,-150,300 2>&1 | grep -iE "error|line"
/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe -B -c "
from PIL import Image
a=Image.open('ref/queen_original.png').convert('RGB'); S=Image.new('RGB',(4800,1600)); S.paste(Image.open('work/p/_a1.png').convert('RGB'),(0,0)); S.paste(a.crop((457,65,587,195)).resize((800,800),3),(4000,0)); S.paste(a.crop((268,0,568,300)).resize((800,800),3),(4000,800)); S.save('work/p/_x.png')"
