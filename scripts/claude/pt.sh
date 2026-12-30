# 파츠 하나를 끝까지: 이름(모형) 입력이름 면수 그림크기 펴기 두께 [pt_tex 나머지 인자]
cd /d/ai-tools/queen-local3d-1229; P=/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe; B="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"; n=$1; i=$2; a=$3; z=$4; it=$5; th=$6; shift 6
[ -n "$SKIP" ] || { rm -f work/f/${n}_cam.json work/f/${n}_flow.npz; $P -X utf8 -B scripts/pt_pre.py ${SRC:-work/pixalmv_${n}_1536.glb} $n $it $th $CULL && "$B" -b --factory-startup -noaudio -P scripts/pt_low.py -- $n $a 2>&1 | grep -E "면|조각|끝|Err|err|line"; }
$P -X utf8 -B scripts/pt_tex.py $n $i $z "$@" && "$B" -b --factory-startup -noaudio -P scripts/pt_view.py -- $n work/f/${n}_view.png ${EL:-0} 460 2>&1 | grep -iE "error|trace|line"; date +%T
