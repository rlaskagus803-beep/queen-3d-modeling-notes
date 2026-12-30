import ctypes, json, os, socket, sys, time, subprocess, threading
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import HTTPError
import traceback
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')
comfy=Path('C:/Users/USER/AppData/Local/Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI')
job=sys.argv[1]
assert job.replace('_','').isalnum()
seeds=[job]
suffix=sys.argv[2] if len(sys.argv)>2 else ''
assert suffix=='' or suffix.isdigit()
timer=time.monotonic
opener=build_opener(ProxyHandler({}))
logpath=root/'log'/f'comfy_{job}_{suffix}.log'
monpath=root/'log'/f'memory_{job}_{suffix}.csv'
def mem():
    v=(ctypes.c_uint64*8)()
    v[0]=64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(v))
    return v[2]/(2**30), v[4]/(2**30)
def gpu():
    value=subprocess.check_output(['C:/Windows/System32/nvidia-smi.exe','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],creationflags=subprocess.CREATE_NO_WINDOW,timeout=8).decode().strip()
    return float(value)
print('Start',mem(),gpu(),flush=True)
assert mem()[0]>=10.5
assert gpu()<=85
for seed in seeds:
    assert not list((root/'output').glob(f'{seed}_*.glb'))
    assert (root/'jobs'/f'prompt_{seed}.json').is_file()
with socket.socket() as s:
    s.bind(('127.0.0.1',0))
    port=s.getsockname()[1]
url=f'http://127.0.0.1:{port}'
def api(key,payload=None):
    request=Request(url+key,data=payload,headers={'Content-Type':'application/json'} if payload else {})
    try:
        with opener.open(request,timeout=12) as resp:
            return json.loads(resp.read())
    except HTTPError as e:
        print('API error',e,e.read().decode(),flush=True)
        raise
env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TEMP=str(root/'tmp'),TMP=str(root/'tmp'),TORCH_HOME=str(root/'tmp'/'torch'),TORCHINDUCTOR_CACHE_DIR=str(root/'tmp'/'inductor'),CUDA_CACHE_DISABLE='1',TRITON_CACHE_DIR=str(root/'tmp'/'triton'))
flags=['--listen','127.0.0.1','--port',str(port),'--disable-pinned-memory','--cache-none','--fast-disk','--disable-all-custom-nodes','--offline','--disable-auto-launch','--disable-assets','--base-directory',str(root),'--temp-directory',str(root/'tmp'),'--models-directory','D:/ai-tools/comfy-models','--database-url','sqlite:///:memory:']
done=threading.Event()
state={'phase':'startup','min':999,'max':0}
with logpath.open('xb') as log, monpath.open('x',buffering=1) as meter:
    meter.write('elapsed,phase,free_GiB,commit_GiB,temperature_C\n')
    begin=timer()
    worker=subprocess.Popen([str(comfy/'.venv/Scripts/python.exe'),'-B','-u','-X','utf8',str(comfy/'main.py')]+flags,env=env,cwd=str(root),stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    print('pid',worker.pid,'port',port,flush=True)
    def watch():
        bad=0
        temperature=0
        last=0
        while not done.is_set():
            try:
                phy,commit=mem()
                bad=bad+1 if phy<2 else 0
                if timer()-last>2:
                    temperature=gpu()
                    last=timer()
                meter.write(f"{timer()-begin:.1f},{state['phase']},{phy:.3f},{commit:.3f},{temperature:.2f}\n")
                state.update(min=min(state['min'],phy),max=max(state['max'],temperature))
                if bad>=5 or phy<0.6 or commit<4 or temperature>85:
                    raise RuntimeError(f'Safety stop: {phy}, {commit}, {temperature}, low_count {bad}')
            except Exception as e:
                print('Guard stop',repr(e),flush=True)
                if worker.poll() is None:worker.terminate()
                return
            done.wait(1)
    watcher=threading.Thread(target=watch,daemon=True)
    watcher.start()
    try:
        for i in range(120):
            if worker.poll() is not None:raise RuntimeError(f'Comfy quit: {worker.returncode}')
            try:
                with socket.create_connection(('127.0.0.1',port),timeout=1):break
            except OSError:time.sleep(1)
        else: raise TimeoutError('ComfyUI not ready')
        print('Comfy ready',api('/system_stats')['system']['comfyui_version'],flush=True)
        for seed in seeds:
            if mem()[0]<10.5:raise RuntimeError(f'Not enough RAM for {seed}: {mem()[0]} GiB')
            state.update(phase=str(seed),min=mem()[0],max=gpu())
            start=timer()
            queued=api('/prompt',(root/'jobs'/f'prompt_{seed}.json').read_bytes())
            print('submitted',seed,queued,flush=True)
            key=queued['prompt_id']
            last=start
            while True:
                if worker.poll() is not None:raise RuntimeError(f'Process stopped {worker.returncode}')
                hist=api('/history/'+key)
                if key in hist:break
                if timer()-last>35:
                    print('running',seed,round(timer()-start),mem(),state,flush=True)
                    last=timer()
                time.sleep(2)
            result=hist[key]
            with (root/'log'/f'result_{seed}_{suffix}.json').open('x',encoding='utf8') as ff:json.dump(result,ff,indent=2)
            print('completed',seed,result['status']['status_str'],timer()-start,state,flush=True)
            if result['status']['status_str']!='success':
                print('failure',str(result['status'])[:2000],flush=True)
                raise RuntimeError('stop on failed prompt')
            files=list((root/'output').glob(f'{seed}_*.glb'))
            print('Output',[(str(p),p.stat().st_size) for p in files],flush=True)
            assert len(files)==1 and files[0].stat().st_size>0
    finally:
        done.set()
        watcher.join(timeout=10)
        if worker.poll() is None:
            worker.terminate()
            worker.wait(timeout=30)
print('Closed isolated ComfyUI',flush=True)
