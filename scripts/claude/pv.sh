# 색 입히고 찍기. 인자: 모델파일이름 입력이름 각도 짧은이름 [편 glb]
cd /d/ai-tools/queen-local3d-1229; P=/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe; R=D:/ai-tools/queen-local3d-1229
$P -B scripts/paintf.py work/$1.glb work/in_$2.png $3 part/head/$4.glb $5 && "/c/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b --factory-startup -noaudio -P scripts/headshot.py -- $R/work/s $R/part/head/$4.glb 2>&1 | grep -iE "error|Trace"; $P -B scripts/zstrip.py part/head/z_$4.png $4
