import os, sys, time, json, subprocess
from pathlib import Path
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')
src=root/'src'
tmp=root/'tmp'
env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp),BLENDER_USER_CONFIG=str(tmp/'config'),BLENDER_USER_DATAFILES=str(tmp/'data'),BLENDER_USER_SCRIPTS=str(tmp/'scripts'),PYTHONDONTWRITEBYTECODE='1')
blender=['C:/Program Files/Blender Foundation/Blender 5.3/blender.exe','--background','--factory-startup','--offline-mode','--python-exit-code','2','--python']
py=[sys.executable,'-B','-u','-X','utf8']
last=time.monotonic()
while time.monotonic()-last<1200:
    files=sorted((root/'output').glob('*_00001_.glb'))
    todo=[]
    for f in files:
        key=f.stem.split('_00001_')[0]
        if (root/'qa'/f'grey_{key}.png').exists():continue
        status=list((root/'log').glob(f'result_{key}_*.json'))
        if status and time.time()-status[-1].stat().st_mtime>3:todo.append(f)
    if not todo:
        if (root/'jobs'/'finish').exists() and all(list((root/'output').glob(x.stem+'_*.glb')) for x in (root/'jobs').glob('*.ready')):break
        time.sleep(5)
        continue
    f=todo[0]
    key=f.stem.split('_00001_')[0]
    print('Inspecting',key,flush=True)
    with (root/'log'/f'qa_{key}.log').open('xb') as log:
        for cmd in [py+[str(src/'geom.py'),key],blender+[str(src/'inspect_glb.py'),'--',str(f)],blender+[str(src/'islands.py'),'--',str(f)],py+[str(src/'sheet.py'),key]]:
            subprocess.run(cmd,env=env,cwd=str(root),stdout=log,stderr=subprocess.STDOUT,check=True)
    rows=json.loads((root/'qa'/(f.stem+'_islands.json')).read_text())
    print('QA complete',key,'islands',len(rows),'exterior disconnected',sum(not row['main_triangle_intersections'] and any(row['unobstructed_vertices_by_direction']) for row in rows),flush=True)
    last=time.monotonic()
