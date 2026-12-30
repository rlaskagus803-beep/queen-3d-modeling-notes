"""원화에서 배경을 뺀 마스크를 만든다. 그래픽카드를 안 쓰고 CPU로만 돌린다. 자기가 켠 서버만 끈다."""
import shutil, subprocess, sys, time
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, r'D:\ai-tools\char-turntable\skill\anime-char-sheet\scripts')
import turn_local as T
R = Path(r'D:\ai-tools\queen-local3d-1229'); BASE = Path(r'D:\ai-tools\comfy-base'); C = Path(r'C:\Users\USER\AppData\Local\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI')
print('남은 램, 약속 메모리', T.memory())
if T.memory()[0] < 7: sys.exit('램이 모자라 시작하지 않음')
shutil.copy(R / 'ref/queen_original.png', BASE / 'input/queen3d_original.png')
g = {'1': {'class_type': 'LoadImage', 'inputs': {'image': 'queen3d_original.png'}},
     '2': {'class_type': 'LoadBackgroundRemovalModel', 'inputs': {'bg_removal_name': 'birefnet.safetensors'}},
     '3': {'class_type': 'RemoveBackground', 'inputs': {'bg_removal_model': ['2', 0], 'image': ['1', 0]}},
     '4': {'class_type': 'MaskToImage', 'inputs': {'mask': ['3', 0]}},
     '5': {'class_type': 'SaveImage', 'inputs': {'images': ['4', 0], 'filename_prefix': 'queen3d/mask'}}}
import os
env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
log = open(R / 'log/comfy_mask.txt', 'w')
sp = subprocess.Popen([str(C / '.venv/Scripts/python.exe'), 'main.py', '--cpu', '--listen', '127.0.0.1', '--port', '8199', '--base-directory', str(BASE), '--models-directory', r'D:\ai-tools\comfy-models', '--disable-auto-launch', '--disable-assets', '--disable-all-custom-nodes'], cwd=C, stdout=log, stderr=log, env=env, creationflags=0x08000000 | 0x00004000)
U = 'http://127.0.0.1:8199'; t0 = time.time()
try:
    while True:
        try: T.ask(U + '/object_info', timeout=30); break
        except Exception:
            if sp.poll() is not None or time.time() - t0 > 180: sys.exit('서버가 안 켜짐')
            time.sleep(2)
    pid = T.ask(U + '/prompt', {'prompt': g})['prompt_id']; t1 = time.time()
    while not (h := T.ask(U + '/history/' + pid).get(pid)):
        if T.memory()[0] < 2.5 or time.time() - t1 > 400: sys.exit(f'멈춤, 남은 램 {T.memory()[0]:.1f}')
        time.sleep(1)
    print(h['status']['status_str'], f'{time.time() - t1:.0f}초')
    f = h['outputs']['5']['images'][0]; shutil.copy(BASE / 'output' / f['subfolder'] / f['filename'], R / 'work/mask_raw.png')
finally:
    subprocess.run(['taskkill', '/PID', str(sp.pid), '/T', '/F'], capture_output=True, creationflags=0x08000000)
