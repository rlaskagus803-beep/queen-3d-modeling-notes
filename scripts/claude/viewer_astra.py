"""아스트라 그림을 넣은 비교 화면: v2를 바탕으로 새 파일을 만든다. 인자: 출력이름 (out/세시안_비교 안)"""
import base64, io, pathlib, sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
B = pathlib.Path('D:/ai-tools/queen-local3d-1229'); O = B / 'out/세시안_비교'; p = O / (sys.argv[1] + '.html'); assert not p.exists()
s = (O / '왕비님_세시안_비교_가벼운판_v2.html').read_text(encoding='utf-8')
YAW, FOOT, TOP, AXIS = 33, 1820, 73, 685  # 그림이 본 각도, 그림 속 발끝과 왕관 끝 줄, 몸 가운데 칸
a = np.array(Image.open(B / 'work/astra/astra_원본.png')); assert a.shape[2] == 4
i = nd.distance_transform_edt(a[..., 3] < 250, return_distances=False, return_indices=True); c = a.copy(); c[..., :3] = a[..., :3][tuple(i)]  # 투명한 가장자리에 검은 테가 안 생기게 옆 색을 넓힌다
m = a[..., 3] > 8; c[m] = a[m]; f = io.BytesIO(); Image.fromarray(c).save(f, 'WEBP', quality=93, alpha_quality=100, exact=True, method=6); print('그림', round(len(f.getvalue()) / 1024), 'KB'); h, w = a.shape[:2]
def r(x, y, n=1):
    global s; assert s.count(x) == n, (s.count(x), x[:80]); s = s.replace(x, y)
r('<title>왕비님 세 시안 비교 (가벼운 판)</title>', '<meta name="viewport" content="width=device-width,initial-scale=1"><title>왕비님 비교: 아스트라와 세 시안</title>')
r('#names{position:fixed;inset:0;display:flex;pointer-events:none}', '#names{position:fixed;inset:0;pointer-events:none}')
r('#names div{flex:1;text-align:center;padding:14px 8px;font-weight:700;font-size:20px}', '#names div{position:absolute;text-align:center;padding:12px 6px;font-weight:700;font-size:19px;line-height:1.25}')
r('#names div+div{border-left:2px solid #fff}', '#names .l{border-left:2px solid #fff}#names .t{border-top:2px solid #fff}')
r('</style></head>', '#bar{align-items:center}#bar em{font-style:normal;font-size:14px;color:#5b5563;align-self:center}#bar span{flex-wrap:wrap;justify-content:center}\n@media(max-width:700px){#bar{gap:6px 12px;padding:8px 6px}#bar span{gap:4px}button{font-size:13px;padding:7px 8px}#bar em{display:none}#names div{font-size:14px;padding:6px 3px}#names small{font-size:11px;margin-top:0}}\n</style></head>')
x = s.index('<div id="bar">'); y = s.index('<div id="msg">')
s = s[:x] + '''<div id="bar">
<span id="show"><em>볼 것</em><button data-p="art">원화</button><button data-p="astra" class="on">아스트라</button><button data-p="0" class="on">① 챠라쿠루</button><button data-p="1" class="on">② 반통짜</button><button data-p="2" class="on">③ 파츠판</button></span>
<span id="views"><em>각도</em><button data-v="%d">그림과 같은 각도</button><button data-v="0">앞</button><button data-v="90">옆</button><button data-v="180">뒤</button><button data-v="face">얼굴</button></span>
<span id="modes"><button data-m="flat" class="on">색 그대로</button><button data-m="lit">조명 켜기</button><button data-m="gray">모양만(회색)</button></span>
<span><button id="spin">자동으로 돌리기</button><button id="arm" class="on">챠라쿠루 팔 내리기</button></span>
</div>
''' % YAW + s[y:]
r('<img id="artimg"', '<img id="astraimg" alt="" style="display:none" src="data:image/webp;base64,' + base64.b64encode(f.getvalue()).decode() + '">\n<img id="artimg"')
r('new T.PerspectiveCamera(22,1,.05,50)', 'new T.PerspectiveCamera(FV,1,.05,60)'); r('const H=1.7,', f'const YAW={YAW},FV=8,DK=Math.tan(11*Math.PI/180)/Math.tan(FV/2*Math.PI/180),H=1.7,')  # 그림이 원근이 거의 없는 화면이라 화각을 좁힌다
r('ctl.minDistance=.6;ctl.maxDistance=12;', 'ctl.minDistance=.6*DK;ctl.maxDistance=12*DK;')
x = s.index("let art=false,spin=false"); y = s.index('function mode(m)')
s = s[:x] + '''const Q={s:new T.Scene()};Q.s.background=new T.Color(BG);{const im=$('#astraimg');await im.decode();const t=new T.Texture(im);t.colorSpace=T.SRGBColorSpace;t.needsUpdate=true;const k=H/%d,p=new T.Mesh(new T.PlaneGeometry(%d*k,%d*k),new T.MeshBasicMaterial({map:t,transparent:true}));p.position.set((%s-%d)*k,(%d-%s)*k,0);Q.s.add(p)}
let spin=false,free=false,S0='',on={art:false,astra:true,0:true,1:true,2:true},cells=[];const camC=cam.clone(),AX=new T.Vector3();
const n3=x=>Math.round(x.tri).toLocaleString();
// 칸 나누기: 넓은 화면은 한 줄, 세로로 긴 화면은 두 칸씩
function lay(){const L=[...(on.art?[[C,'원화','그림 (돌아가지 않아요)']]:[]),...(on.astra?[[Q,'아스트라','그림 한 장 (돌아가지 않아요)']]:[]),...M.map((x,i)=>[x,x.t,`면 ${n3(x)}개`]).filter((x,i)=>on[i])],W=innerWidth,F=innerHeight-$('#bar').offsetHeight,n=L.length,c=W<F*.9&&n>2?2:n,r=Math.ceil(n/c),w=W/c,h=F/r;
cells=L.map(([x,t,u],i)=>({x,t,u,X:i%%c*w,Y:Math.floor(i/c)*h,w,h}));$('#names').innerHTML=cells.map(e=>`<div class="${e.X>1?'l ':''}${e.Y>1?'t':''}" style="left:${e.X}px;top:${e.Y}px;width:${e.w}px;height:${e.h}px;${e.x===C?'color:#fff':''}">${e.t}<small${e.x===C?' style="color:#ccc"':''}>${e.u}</small></div>`).join('')}
const HI=()=>innerWidth<=700?44:66;
let V0=String(YAW);function view(v,g){V0=v;free=false;const f=g||v==='face',a=(v==='face'?YAW:+v)*Math.PI/180,as=cells[0].w/(cells[0].h-HI()),d=(f?1.15:4.75)*DK*Math.max(1,(f?.62:.6)/as),y=f?1.46:.83;ctl.target.set(0,y,0);cam.position.set(Math.sin(a)*d,y,Math.cos(a)*d);ctl.update();mark(v)}
const mark=v=>document.querySelectorAll('#views button').forEach(b=>b.classList.toggle('on',b.dataset.v===v));
''' % (FOOT - TOP, w, h, w / 2, AXIS, FOOT, h / 2) + s[y:]
x = s.index('function draw(){'); y = s.index('const q=new URLSearchParams')
s = s[:x] + '''function draw(){
  const W=innerWidth,F=innerHeight,hi=HI(),k=W+'x'+F+'x'+$('#bar').offsetHeight;if(S0!==k){R.setSize(W,F);S0=k;lay();if(!free)view(V0)}
  const d=cam.position.distanceTo(ctl.target);R.setViewport(0,0,W,F);R.setScissor(0,0,W,F);R.setClearColor(BG);R.clear();
  for(const e of cells){const x=e.x,flat=x===C||x===Q,c=flat?camC:cam,b=F-e.Y-e.h,Hh=e.h-hi;if(flat){AX.setFromMatrixColumn(cam.matrixWorld,0);const tx=ctl.target.dot(AX);camC.position.set(tx,ctl.target.y,d);camC.lookAt(tx,ctl.target.y,0)}
  c.near=Math.max(.05,d-2.5);c.far=d+4;c.aspect=e.w/Hh;c.updateProjectionMatrix();if(x===C){R.setScissor(e.X,b,e.w+1,e.h);R.setClearColor(0x0c0b0c);R.clear()}R.setViewport(e.X,b,e.w,Hh);R.setScissor(e.X,b,e.w+1,Hh);R.render(x.s,c)}
}
''' + s[y:]
r("view('0');\n", 'lay();view(V0);\n')
r("$('#spin').onclick=e=>{spin=!spin;", "$('#show').onclick=e=>{const k=e.target.dataset.p;if(!k||on[k]&&cells.length<2)return;on[k]=e.target.classList.toggle('on');lay();if(!free)view(V0)};\nctl.addEventListener('start',()=>{free=true;mark('')});\n$('#spin').onclick=e=>{spin=!spin;free=true;mark('');")
r("$('#art').onclick=e=>{art=e.target.classList.toggle('on');names();view(V0)};\n", '')
r("if(q.get('art'))$('#art').click();", "if(q.get('art'))document.querySelector('[data-p=art]').click();")
assert 'names()' not in s
p.write_text(s, encoding='utf-8'); print(p.name, round(p.stat().st_size / 2 ** 20, 2), 'MB')
