# 조립 -> 앞모습 -> 원화와 맞추기: fit2.sh 처음|이어
cd /d/ai-tools/queen-local3d-1229; P=/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe; R=D:/ai-tools/queen-local3d-1229
fr(){ "/c/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b --factory-startup -noaudio -P scripts/qlook.py -- $R/work/p/$1 0 -6.6,-608,1216 832x1216 - x=0 $2 2>&1 | grep -iE "error|line "; }
[ "$1" = 처음 ] && rm -f work/p/gw.npz
$P -X utf8 -B scripts/asm2.py | tail -1 | cut -c1-20; [ ${PIPESTATUS[0]} = 0 ] || exit 1; "/c/Program Files/Blender Foundation/Blender 5.3/blender.exe" -b --factory-startup -noaudio -P scripts/inner.py 2>&1 | grep -E "지운|Error|line "; fr g0 & fr g0id id & wait
if [ "$1" = 처음 ]; then $P -X utf8 -B scripts/gw.py work/p/g0_0.png work/p/gw.npz; else $P -X utf8 -B scripts/gw.py work/p/g0_0.png work/p/gw_new.npz work/p/gw.npz; fi
