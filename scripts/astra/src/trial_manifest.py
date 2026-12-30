import json,csv,os,hashlib
from pathlib import Path
root=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전신_02')
head=Path('C:/Users/USER/OneDrive/문서/ChatGPT/3D모델링개선팀/왕비님_삼면도_재현시험/전단계보충_01')
source=Path('D:/ai-tools/queen-local3d-1229/out/세시안_원화/0_맨_처음_전신_원화.png')
docs=[Path('C:/Users/USER/Downloads')/n for n in ('총정리본_보고서형_30쪽_1229.pdf','AI카페_3D작업_총정리본_1229_2단계보충.pdf','AI카페_3D작업_총정리본_1229_전단계보충.pdf')]
def entry(p):
    return {'path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
def read(p):return json.loads(p.read_text(encoding='utf8'))
master=read(root/'qa'/'trial_sources.json')
report={'source':entry(source),'reports':[entry(p) for p in docs],'mode':'왕비님 파츠판 / 5단계 원시 GLB / 미조립','overrides':['민머리와 장식의 원화 기반 정사각형 입력도 Google Flow로 생성','다리 입력만 불투명한 검은 브리프로 변경','부츠 단독 재시도 성공 후부터 시험 전용 RAM 중단과 대기 해제. 메모리 기록 및 GPU 85°C 중단 유지','게임 화면 크기 검수는 제외'],'flow':{'settings':'Nano Banana 3, 2K, x1, 사고 수준 높음, 에이전트 끔. 가로 시트 16:9, 개별 부품 1:1. 생성 전 0 크레딧 표시 확인','files':{}},'parts':{}}
for tag,name in master['downloads'].items():
    frame=root/'flow'/(tag+'.png')
    report['flow']['files'][tag]={**entry(frame),'download':name}
assert set(master['downloads'])==set(p.stem for p in (root/'flow').glob('*.png'))
for key,(name,flowkeys) in master['parts'].items():
    project=head if key=='head_42' else root
    stem=key+'_00001_'
    glb=project/'output'/(stem+'.glb')
    row={'name':name,'source_frames':flowkeys,'seed':int(key.split('_')[-1])}
    report['parts'][key]=row
    if not glb.is_file():
        row['status']='blocked'
        r=read(root/'log'/f'result_{key}_.json')
        errors=[item for code,item in r['status']['messages'] if code=='execution_error']
        row['errors']=[{k:x[k] for k in ['node_id','node_type','exception_type','exception_message']} for x in errors]
        row['graph']=entry(root/'jobs'/f'prompt_{key}.json')
        row['log']=entry(root/'log'/f'result_{key}_.json')
        continue
    row.update(status='raw_glb',glb=entry(glb))
    if project==head: continue
    prompt=project/'jobs'/f'prompt_{key}.json'
    g=read(prompt)['prompt']
    row['graph']=entry(prompt)
    row['normalized_inputs']=[entry(root/'input'/node['inputs']['image']) for node in g.values() if node['class_type']=='LoadImage']
    geo=read(root/'qa'/f'geometry_{key}.json')['meshes'][0]
    row['raw_triangles']=geo['triangles']
    row['raw_vertices']=geo['vertices']
    row['raw_components']=geo['components_with_faces']
    info=read(root/'check'/stem/'import.json')
    row['blender_faces']=sum(o['faces'] for o in info['objects'])
    islands=read(root/'qa'/(stem+'_islands.json'))
    row['visible_without_intersecting_faces']=sum(not i['main_triangle_intersections'] and any(i['unobstructed_vertices_by_direction']) for i in islands)
    row['visible_with_positive_gap_in_ten_directions']=sum(not i['main_triangle_intersections'] and i['min_vertex_to_main']>0 and any(i['unobstructed_vertices_by_direction']) for i in islands)
    if key=='backhairv5_11':row['contact_evidence']='90면, 64면 조각은 본체와 동일한 점 좌표가 각각 1개, 3개임. 접점에서 용접되지는 않음.'
    row['gray_review']=entry(root/'qa'/f'grey_{key}.png')
    assert len(list((root/'check'/stem).glob('grey_*.png')))==10
    assert len(list((root/'check'/stem).glob('rgb_*.png')))==4
    inputs=read(root/'qa'/(key.rsplit('_',1)[0]+'_input.json'))
    heights=[p[-1] for p in inputs.values()]
    row['input_height_spread_pct']=round(100*(max(heights)-min(heights))/max(heights),3)
    suffix='2' if key=='boot_11' else ''
    result=read(root/'log'/f'result_{key}_{suffix}.json')
    assert result['status']['status_str']=='success'
    with (root/'log'/f'memory_{key}_{suffix}.csv').open() as f:
        measures=[m for m in csv.DictReader(f) if m['phase']==key]
    row['lowest_free_GiB']=min(float(m['free_GiB']) for m in measures)
    row['highest_temperature_C']=max(float(m['temperature_C']) for m in measures)
    row['inference_seconds']=round(float(measures[-1]['elapsed'])-float(measures[0]['elapsed']),1)
    print(key,row['raw_triangles'],row['visible_with_positive_gap_in_ten_directions'],row['lowest_free_GiB'],row['highest_temperature_C'])
report['limits']=['장미는 25번 RemeshMesh에서 GPU 메모리 부족으로 GLB를 저장하지 못함.','24쪽 6단계 2번. 두께 5를 유지하고 벽 경계에서 잰 계산과 공기 칸 중심에서 잰 계산에서 모두 상체와 밑창 파손. 별도 검수판 참조. 두 결과 모두 조립 제외.','26쪽. 회색 머리와 앞머리가 같은 메시의 최대 연결 성분에 있어 3D 경계 절차 미확인.','상체 등에는 입력에 없던 끈 모양이 희미하게 있음.','손 입력은 정면과 뒷면의 손목 기울기가 완전히 대칭이지 않음.','시드 7 치마는 문서에 선택된 시드만 사용. 3, 11, 42 비교 실험 미실시.','6단계 이후 조립·최종 채색·별도 얼굴·표정·내보내기 미검증.']
with (root/'qa'/'provenance.json').open('x',encoding='utf8') as f:json.dump(report,f,indent=2,ensure_ascii=False)
