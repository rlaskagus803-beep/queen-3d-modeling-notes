"""세 시안 비교 화면의 ③을 새 판으로 바꾼다. viewer7.py 판이름(예: v3)"""
import sys, pathlib; n = sys.argv[1]; R = pathlib.Path('D:/ai-tools/queen-local3d-1229'); s = (R / 'scripts/viewer6.py').read_text(encoding='utf-8').replace('파츠판_v2.glb', f'파츠판_{n}.glb').replace(".replace('/*MODULES*/'", f".replace('③ Pixal3D 파츠판', '③ Pixal3D 파츠판 {n}').replace('/*MODULES*/'"); assert f'파츠판_{n}.glb' in s; exec(s)
