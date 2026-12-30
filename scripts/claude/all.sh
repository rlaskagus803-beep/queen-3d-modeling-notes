cd /d/ai-tools/queen-local3d-1229; P="/c/Users/USER/AppData/Local/Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/Scripts/python.exe"
for a in "pixal full 42" "trellis full 42" "pixalmv full 42" "pixal head 42" "trellis head 42"; do for r in 1536 1536 1280; do "$P" -u -X utf8 -B scripts/gen.py $a $r && break; sleep 15; done; done
ls -la work/*.glb
