"""그림을 PC의 Pixal3D나 TRELLIS.2로 GLB로 만든다.
인자: 모델(pixal|trellis|pixalmv) 입력이름(full|head) 씨앗 [해상도]. pixalmv는 앞, 왼쪽, 뒤 세 장(in_이름_front, left, back)을 쓴다. 오른쪽은 왼쪽을 뒤집은 것과 같아서 빼고 램을 아낀다. 두 모델에 같은 입력, 같은 씨앗, 같은 단계 수를 쓴다.
그래픽카드와 램이 빌 때까지 기다렸다가 시작하고, 자기가 켠 서버만 끈다."""
import ctypes, json, shutil, subprocess, sys, time
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, r'D:\ai-tools\char-turntable\skill\anime-char-sheet\scripts')
import turn_local as T
R = Path(r'D:\ai-tools\queen-local3d-1229'); BASE = Path(r'D:\ai-tools\comfy-base'); C = Path(r'C:\Users\USER\AppData\Local\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI')
model, part, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); res = int(sys.argv[4]) if len(sys.argv) > 4 else 1536
NOW = 'now' in sys.argv  # 제작자가 "그냥해"라고 해서 게임이 켜진 채로 돌릴 때(2026-12-29 01:50)
tag = f'{model}_{part}_{seed}_{res}'; out = R / f'work/{tag}.glb'
if out.exists(): print(tag, '이미 있음'); sys.exit(0)
GAMES = ('zenlesszonezero.exe', 'hollowmarch', 'ripg')
def game():
    t = subprocess.run(['tasklist', '/FO', 'CSV', '/NH'], capture_output=True, text=True, errors='replace', creationflags=0x08000000).stdout.lower(); return [x for x in GAMES if x in t]
while game() and not NOW: time.sleep(20)  # 제작자가 게임을 하는 동안은 시작하지 않는다
if NOW:
    for _ in range(40):
        if T.memory()[0] > 9 and T.memory()[1] > 14: break
        time.sleep(15)
    else: sys.exit(f'램이 {T.memory()[0]:.1f}GB뿐이라 시작 못 함')
else: T.wait(dict(start_ram_gb=10.5, start_commit_gb=14, busy_vram_gb=5.5, wait_minutes=600))
import socket
while socket.socket().connect_ex(('127.0.0.1', 8199)) == 0: T.say('다른 스레드가 8199를 쓰는 중, 기다림'); time.sleep(30)
if game() and not NOW: sys.exit('게임이 다시 켜져서 다음에')
V = [f'{part}_{v}' for v in ('front', 'left', 'back')] if model == 'pixalmv' else [part]
for v in V: shutil.copy(R / f'work/in_{v}.png', BASE / f'input/queen3d_{v}.png')
g = {}
def n(ct, **i): k = str(len(g) + 1); g[k] = {'class_type': ct, 'inputs': i}; return k
im = [n('LoadImage', image=f'queen3d_{V[0]}.png'), 0]; cv = [n('CLIPVisionLoader', clip_name='dino_v3_L_naf_fp32.safetensors'), 0]
sv = [n('VAELoader', vae_name='trellis_2_shape_vae_bf16.safetensors'), 0]; tv = [n('VAELoader', vae_name='trellis_2_texture_vae_bf16.safetensors'), 0]
if model == 'pixal':
    geo = n('MoGeInference', moge_model=[n('LoadMoGeModel', model_name='moge_2_vitl_normal_fp16.safetensors'), 0], image=im, resolution_level=9, fov_x_degrees=0, batch_size=4, force_projection=True, apply_mask=True, refine_steps=3)
    fov = n('MoGeGeometryToFOV', moge_geometry=[geo, 0], axis='horizontal', unit='degrees'); n('PreviewAny', source=[fov, 0])
    co = n('Pixal3DConditioning', clip_vision_model=cv, image=im, camera_angle_x=[fov, 0]); u = 'pixal3d_int8_convrot.safetensors'
elif model == 'pixalmv':
    L = {v.split('_')[-1]: [n('LoadImage', image=f'queen3d_{v}.png'), 0] for v in V[1:]}
    co = n('Pixal3DMultiViewConditioning', clip_vision_model=cv, fov=20.0, front=im, **L); u = 'pixal3d_multiview_int8_convrot.safetensors'
else:
    co = n('Trellis2Conditioning', clip_vision_model=cv, image=im); u = 'trellis_2_int8_convrot.safetensors'
m = [n('UNETLoader', unet_name=u, weight_dtype='default'), 0]
cfg = lambda s: [n('CFGOverride', model=m, cfg=1.0, start_percent=s, end_percent=1.0), 0]
m1 = [n('ModelSamplingSD3', model=[n('RescaleCFG', model=cfg(.667), multiplier=.7), 0], shift=5.0), 0]; m2 = [n('RescaleCFG', model=cfg(.769), multiplier=.5), 0]
ks = lambda mo, p, q, la, st, c, sd, sc='normal': [n('KSampler', model=mo, positive=p, negative=q, latent_image=la, seed=sd, steps=st, cfg=c, sampler_name='euler', scheduler=sc, denoise=1.0), 0]
k1 = ks(m1, [co, 0], [co, 1], [n('EmptyTrellis2LatentStructure', batch_size=1), 0], 12, 7.5, seed + 14)
vox = [n('VaeDecodeStructureTrellis2', samples=k1, vae=sv, resolution='32'), 0]; ss = n('Trellis2ShapeStage', positive=[co, 0], negative=[co, 1], voxel=vox); k2 = ks(m2, [ss, 0], [ss, 1], [ss, 2], 20, 7.5, seed)
up = n('Trellis2UpsampleStage', positive=[ss, 0], negative=[ss, 1], shape_latent=k2, vae=sv, target_resolution=res); k3 = ks(m2, [up, 0], [up, 1], [up, 2], 12, 7.5, seed, 'simple')
sh = n('VaeDecodeShapeTrellis', samples=k3, vae=sv); ts = n('Trellis2TextureStage', positive=[up, 0], negative=[up, 1], shape_latent=k3); k4 = ks(m, [ts, 0], [ts, 1], [ts, 2], 12, 1.0, seed + 1)
col = [n('VaeDecodeTextureTrellis', samples=k4, vae=tv, shape_subdivides=[sh, 1]), 0]
rm = n('RemeshMesh', mesh=[sh, 0], resolution=min(1024, res * 3 // 4), sign_mode='udf', band=1.0, project_back=0.0, fix_poles=False, smooth_iters=4, drop_small_components=0.002, precluster_max_verts=20000000,
       **{'sign_mode.qef': False, 'sign_mode.drop_inverted_components': True, 'sign_mode.drop_enclosed_components': False})
dc = n('DecimateMesh', mesh=[rm, 0], target_face_count=900000, placement_mode='midpoint')
pm = n('PaintMesh', mesh=[dc, 0], voxel_colors=col); pre = f'queen3d/{tag}_{time.strftime("%H%M%S")}'; n('SaveGLB', mesh=[pm, 0], filename_prefix=pre)
(R / f'log/graph_{tag}.json').write_text(json.dumps(g, indent=1), 'utf-8')
log = open(R / f'log/comfy_{tag}.txt', 'w'); sp = subprocess.Popen([str(C / '.venv/Scripts/python.exe'), 'main.py', '--listen', '127.0.0.1', '--port', '8199', '--base-directory', str(BASE), '--models-directory', r'D:\ai-tools\comfy-models', '--disable-auto-launch', '--disable-assets', '--disable-all-custom-nodes', '--disable-pinned-memory', '--cache-none', '--fast-disk', *(['--vram-headroom', '0.7'] if NOW else [])], cwd=C, stdout=log, stderr=log, creationflags=0x08000000)
def kids():
    o = subprocess.run(['powershell', '-NoProfile', '-Command', f'Get-CimInstance Win32_Process | Where-Object {{$_.ParentProcessId -eq {sp.pid}}} | ForEach-Object ProcessId'], capture_output=True, text=True, creationflags=0x08000000).stdout.split(); return [sp.pid] + [int(x) for x in o]
def trim():
    for q in PIDS:  # 내가 켠 서버가 모델 파일을 비춘 메모리만 돌려준다
        h = ctypes.windll.kernel32.OpenProcess(0x1F0FFF, False, q)
        if h: ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(h)); ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(h))
U = 'http://127.0.0.1:8199'; t0 = time.time(); mn = 99; mv = 0; bad = 0
try:
    while True:
        try: info = T.ask(U + '/object_info', timeout=30); break
        except Exception:
            if sp.poll() is not None or time.time() - t0 > 180: sys.exit('서버가 안 켜짐')
            time.sleep(2)
    for v in g.values():
        miss = [x for x in info[v['class_type']]['input'].get('required', {}) if x not in v['inputs']]
        if miss: print(v['class_type'], '빠진 값', miss)
    PIDS = kids(); T.say(tag, '시작', res); pid = T.ask(U + '/prompt', {'prompt': g})['prompt_id']; t1 = time.time()
    while not (h := T.ask(U + '/history/' + pid).get(pid)):
        ram, com = T.memory(); mn = min(mn, ram); mv = max(mv, T.gpu()[0])
        if ram < 6: trim(); time.sleep(.5); ram, com = T.memory()  # 돌려준 뒤에 다시 잰다
        bad = bad + 1 if ram < 2 else 0
        if bad >= 5 or ram < .6 or com < 4: sys.exit(f'램 {ram:.1f}GB, 약속 메모리 {com:.1f}GB까지 떨어져 멈춤')
        if time.time() - t1 > 1500: sys.exit('25분 넘음')
        time.sleep(.7)
    T.say(tag, h['status']['status_str'], f'{time.time() - t1:.0f}초, 남은 램 최저 {mn:.1f}GB, 그래픽 메모리 최고 {mv:.1f}GB')
    print('fov', [o for o in h['outputs'].values() if 'text' in o])
    if h['status']['status_str'] != 'success': print(json.dumps(h['status'], ensure_ascii=False)[-2500:]); sys.exit(2)
    for p in sorted((BASE / 'output/queen3d').glob(Path(pre).name + '*')): shutil.copy(p, out); print(p, p.stat().st_size)
finally:
    subprocess.run(['taskkill', '/PID', str(sp.pid), '/T', '/F'], capture_output=True, creationflags=0x08000000)
