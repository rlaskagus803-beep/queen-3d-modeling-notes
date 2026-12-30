"""비교 화면이 blob 주소를 막는 앱 미리보기에서도 열리게 한다: 모듈을 blob 대신 한 스크립트로 잇고, 모형 속 그림을 바로 푼다. 인자: 입력이름 출력이름 (out/세시안_비교 안)"""
import re, sys, pathlib
O = pathlib.Path('D:/ai-tools/queen-local3d-1229/out/세시안_비교'); s = (O / (sys.argv[1] + '.html')).read_text(encoding='utf-8'); assert not (O / (sys.argv[2] + '.html')).exists()
def cut(i):
    global s; a = s.index(f'<script type="text/plain" id="m-{i}">'); b = s.index('</script>', a); t = s[a:b].split('>', 1)[1]; s = s[:a] + s[b + 9:]; return t
def wrap(t, name, ret=None):
    t = re.sub(r"^import \{([^}]*)\} from '([^']+)';", lambda m: 'const {' + re.sub(r'(\w+) as (\w+)', r'\1: \2', m[1]) + '} = ' + {'three': 'M_three', './BufferGeometryUtils.js': 'M_bgu'}[m[2]] + ';', t, flags=re.M)
    ex = re.findall(r'^export (?:function|class|const) (\w+)', t, flags=re.M); t = re.sub(r'^export (?=function|class|const)', '', t, flags=re.M)
    def fin(m): ps = [p.strip() for p in m[1].split(',') if p.strip()] + ex; return 'return {' + ', '.join(f'{p.split(" as ")[1]}: {p.split(" as ")[0]}' if ' as ' in p else p for p in ps) + '};'
    t, n = re.subn(r'^export \{([^}]*)\};\s*$', fin, t, flags=re.M); assert n == 1 and not re.search(r'^(import|export)\b', t, flags=re.M), (name, n); return f'const M_{name} = (() => {{\n{t}\n}})();\n'
mods = ''.join(wrap(cut(i), i) for i in ('three', 'bgu', 'gltf', 'orbit'))
a = s.index('const src=i=>document.getElementById(i)'); b = s.index('const bytes='); s = s[:a] + 'const T=M_three,{GLTFLoader}=M_gltf,{OrbitControls}=M_orbit;\n' + r'''// 모형 속 그림을 blob 주소 없이 바로 푼다 (미리보기 틀이 blob 주소를 막는다)
const viaImage=(u,type)=>new Promise((ok,no)=>{let t='';for(let i=0;i<u.length;i+=8192)t+=String.fromCharCode.apply(null,u.subarray(i,i+8192));const m=new Image();m.onload=()=>ok(m);m.onerror=()=>no(new Error('그림을 풀지 못했어요'));m.src='data:'+type+';base64,'+btoa(t)});
const newLoader=()=>new GLTFLoader().register(P=>{P.loadImageSource=i=>{const d=P.json.images[i];if(P.sourceCache[i]!==undefined)return P.sourceCache[i].then(t=>t.clone());return P.sourceCache[i]=P.getDependency('bufferView',d.bufferView).then(async v=>{let m;try{m=await createImageBitmap(new Blob([v],{type:d.mimeType}),{premultiplyAlpha:'none',colorSpaceConversion:'none'})}catch(e){m=await viaImage(new Uint8Array(v),d.mimeType)}const t=new T.Texture(m);t.needsUpdate=true;t.userData.mimeType=d.mimeType;return t})};return{name:'EMBEDDED_IMAGES'}});
''' + s[b:]
assert s.count('new GLTFLoader().parse(B') == 1; s = s.replace('new GLTFLoader().parse(B', 'newLoader().parse(B'); assert s.count('<script type="module">') == 1; s = s.replace('<script type="module">', '<script type="module">\n' + mods)
assert 'createObjectURL(new Blob([t]' not in s; p = O / (sys.argv[2] + '.html'); p.write_text(s, encoding='utf-8'); print(p.name, round(p.stat().st_size / 2 ** 20, 2), 'MB')
