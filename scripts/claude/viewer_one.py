"""세 시안 비교 화면을 파일 하나로 묶는다(모형을 압축해 HTML 안에 넣음). 원래 화면과 모형은 읽기만 한다. 결과: out/세시안_비교/왕비님_세시안_비교_한파일.html"""
import base64, gzip, pathlib
R = pathlib.Path('D:/ai-tools/queen-local3d-1229/out'); O = R / '세시안_비교'; s = (O / '왕비님_세시안_비교.html').read_text(encoding='utf-8')
def rep(a, b):
    global s; assert s.count(a) == 1, (a[:50], s.count(a)); s = s.replace(a, b)
z = lambda f: base64.b64encode(gzip.compress(f.read_bytes(), 9)).decode()
for i, f in enumerate(('1_챠라쿠루_v5', '2_Pixal3D_v4', '3_Pixal3D_파츠판_v4'), 1):
    g = R / f'세시안_GLB/{f}.glb'; assert base64.b64encode(g.read_bytes()).decode() in (O / f'model_{i}.js').read_text('ascii'), f  # 지금 화면의 모형과 같은지
    rep(f'<script src="model_{i}.js"></script>', f'<script type="text/plain" id="GLB_{i}">{z(g)}</script>')
rep("await new Promise((ok,no)=>new GLTFLoader().parse(bytes(b64),'',ok,no))", "await new Response(new Blob([bytes(b64)]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer().then(B=>new Promise((ok,no)=>new GLTFLoader().parse(B,'',ok,no)))")
rep('await load(window[k]);window[k]=null;', 'await load($("#"+k).textContent);$("#"+k).remove();'); p = O / '왕비님_세시안_비교_한파일.html'; p.write_text(s, encoding='utf-8'); print(p.name, round(p.stat().st_size / 2 ** 20, 1), 'MB', '③ Pixal3D 파츠판 v4' in s)
