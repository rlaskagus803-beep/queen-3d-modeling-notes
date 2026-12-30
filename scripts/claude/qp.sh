# 하나씩 뽑고 바로 찍는다. 인자: 모델,입력,씨앗,해상도 ... 실패하면 한 번 더 하고 다음으로 간다.
cd /d/ai-tools/queen-local3d-1229; P="/c/Users/USER/AppData/Local/Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/Scripts/python.exe"; B="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"; R=D:/ai-tools/queen-local3d-1229
for a in "$@"; do IFS=, read m i s r <<< "$a"; t=${m}_${i}_${s}_$r
  for k in 1 2; do "$P" -u -X utf8 -B scripts/gen.py $m $i $s $r now && break; sleep 10; done
  [ -s work/$t.glb ] && "$B" -b --factory-startup -noaudio -P scripts/shot.py -- $R/work/$t.glb $R/work/s/$t $([ ${i:0:4} = head ] && echo 1 || echo 0) 2>&1 | grep -E "BOX|Error|error"
done
