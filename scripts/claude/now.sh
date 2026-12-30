# 게임이 켜진 채로 1024로 뽑는다. 하나가 실패하면 거기서 멈춘다.
cd /d/ai-tools/queen-local3d-1229; P="/c/Users/USER/AppData/Local/Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/Scripts/python.exe"
for a in "$@"; do "$P" -u -X utf8 -B scripts/gen.py ${a//,/ } 42 1024 now || exit 1; done
