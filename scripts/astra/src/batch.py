from pathlib import Path
import sys,subprocess,time,os,ctypes
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')
def ram():
    v=(ctypes.c_uint64*8)()
    v[0]=64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(v))
    return v[2]/2**30
timer=time.monotonic
last=timer()
while timer()-last<900:
    pending=[p for p in sorted((root/'jobs').glob('*.ready')) if not list((root/'output').glob(p.stem+'_*.glb'))]
    if not pending:
        if (root/'jobs'/'finish').exists():break
        time.sleep(6)
        continue
    spec=pending[0]
    if ram()<10.5:
        print('waiting for RAM',ram(),flush=True)
        time.sleep(10)
        continue
    print('RUN',spec.stem,flush=True)
    q=subprocess.run([sys.executable,'-B','-u','-X','utf8',str(root/'src'/'pixal.py'),spec.stem],cwd=str(root))
    if q.returncode:sys.exit(q.returncode)
    last=timer()
    time.sleep(3)
