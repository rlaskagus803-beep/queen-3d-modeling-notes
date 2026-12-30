import sys,time,os,json
from pathlib import Path
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')
def progress(part):
    log=root/'log'/f'comfy_{part}_.log'
    if not log.is_file():return None
    s=log.read_bytes()[-3200:].decode('utf-8',errors='replace').splitlines()
    v=(root/'log'/f'memory_{part}_.csv').read_text().splitlines()[-1]
    return part+' | '+v+' | '+s[-1][:125]
last=''
ts=time.monotonic()
jobs=['rose_42','handv4_42']
while time.monotonic()-ts<1400:
    if all((root/'qa'/f'grey_{key}.png').is_file() for key in jobs):
        print('QA files complete',flush=True)
        break
    state=[]
    for key in jobs:
        if (root/'qa'/f'grey_{key}.png').is_file():state.append(key+' QA')
        elif (root/'output'/f'{key}_00001_.glb').is_file():state.append(key+' GLB')
        else:
            prog=progress(key)
            if prog:state.append(prog)
    note=' ; '.join(state)
    short=note.split(' | ')[-1]
    if short!=last:
        print(note,flush=True)
        last=short
    time.sleep(4)
