"""세 시안 비교 화면을 out/세시안_비교 폴더에 만든다. 인터넷 없이 두 번 눌러 열 수 있게 모두 파일 안에 넣는다. 원본 모형은 읽기만 한다."""
import base64, pathlib
R = pathlib.Path('D:/ai-tools/queen-local3d-1229'); V = pathlib.Path('D:/ai-tools/charakuru/public/vendor'); O = R / 'out/세시안_비교'; O.mkdir(exist_ok=True); b = lambda p: base64.b64encode(pathlib.Path(p).read_bytes()).decode()
for i, f in enumerate(('D:/ai-tools/charakuru-rose-1228/out/왕비님_v5.vrm', R / 'out/왕비님_Pixal3D_v4.glb', R / 'out/왕비님_Pixal3D_파츠판_v2.glb'), 1): (O / f'model_{i}.js').write_text(f'window.GLB_{i}="' + b(f) + '"', encoding='ascii')
m = ''.join(f'<script type="text/plain" id="m-{i}">' + (V / f).read_text(encoding='utf-8').replace('</script', '<\\/script') + '</script>\n' for i, f in (('three', 'three.module.js'), ('bgu', 'BufferGeometryUtils.js'), ('gltf', 'GLTFLoader.js'), ('orbit', 'OrbitControls.js')))
h = (R / 'scripts/viewer6.html').read_text(encoding='utf-8').replace('/*MODULES*/', m + '<img id="artimg" style="display:none" src="data:image/png;base64,' + b(R / 'ref/queen_original.png') + '">\n<!-- three.js r170, MIT License, Copyright 2010-2024 three.js authors -->'); (O / '왕비님_세시안_비교.html').write_text(h, encoding='utf-8')
