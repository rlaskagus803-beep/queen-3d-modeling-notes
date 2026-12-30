# 가까이 찍어 원화와 나란히: look.sh 이름 cx cz 크기 [방향들]
cd /d/ai-tools/queen-local3d-1229; P=/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe; B="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"; R=D:/ai-tools/queen-local3d-1229; D=${5:-0,40,90,180}
"$B" -b --factory-startup -noaudio -P scripts/qlook.py -- $R/work/p/$1 $D $2,$3,$4 900x900 - "${6:-x=0}" $7 2>&1 | grep -iE "error|line "
$P -c "
from PIL import Image
import sys
D='$D'.split(','); L=[Image.open(f'work/p/$1_{k}.png') for k in D]; s=$4/2; x,y=422.6+($2),-($3); a=Image.open('ref/queen_original.png').convert('RGB').crop((int(x-s),int(y-s),int(x+s),int(y+s))).resize((900,900),Image.LANCZOS); o=Image.new('RGB',(900*(len(D)+1),900),(200,200,205)); o.paste(a,(0,0))
for i,q in enumerate(L): o.paste(q,(900*(i+1),0),q)
o.save('work/p/_$1.png')"
