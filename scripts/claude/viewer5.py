"""나란히 보기 화면을 out/나란히보기 폴더에 만든다. 인터넷 없이 두 번 눌러 열 수 있게 모두 파일 안에 넣는다. 원본 모형은 읽기만 한다."""
import base64, pathlib
R = pathlib.Path('D:/ai-tools/queen-local3d-1229'); V = pathlib.Path('D:/ai-tools/charakuru/public/vendor'); O = R / 'out/나란히보기_파츠판'; O.mkdir(exist_ok=True); b = lambda p: base64.b64encode(pathlib.Path(p).read_bytes()).decode()
(O / 'model_a.js').write_text('window.GLB_A="' + b('D:/ai-tools/charakuru-rose-1228/out/왕비님_v5.vrm') + '"', encoding='ascii'); (O / 'model_b.js').write_text('window.GLB_B="' + b(R / 'out/왕비님_Pixal3D_파츠판_v1.glb') + '"', encoding='ascii')
for n in ('v4', 'v2'): (O / f'model_{n}.js').write_text(f'window.GLB_{n}="' + b(R / f'out/왕비님_Pixal3D_{n}.glb') + '"', encoding='ascii')

m = ''.join(f'<script type="text/plain" id="m-{i}">' + (V / f).read_text(encoding='utf-8').replace('</script', '<\\/script') + '</script>\n' for i, f in (('three', 'three.module.js'), ('bgu', 'BufferGeometryUtils.js'), ('gltf', 'GLTFLoader.js'), ('orbit', 'OrbitControls.js')))
h = (R / 'scripts/viewer5.html').read_text(encoding='utf-8').replace('/*MODULES*/', m + '<img id="artimg" style="display:none" src="data:image/png;base64,' + b(R / 'ref/queen_original.png') + '">\n<!-- three.js r170, MIT License, Copyright 2010-2024 three.js authors -->'); (O / '왕비님_나란히보기_파츠판.html').write_text(h, encoding='utf-8')
