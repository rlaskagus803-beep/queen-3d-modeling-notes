"""나란히 보기 화면을 화면 없는 크롬으로 열어 찍는다(자기가 켠 크롬만 끈다)"""
import asyncio, base64, json, subprocess, sys, time, urllib.request, websockets, pathlib, urllib.parse
R = 'D:/ai-tools/queen-local3d-1229'; T = 'C:/Users/USER/AppData/Local/Temp/claude/s/091102523205/scratchpad'; U = 'file:///' + urllib.parse.quote(R + '/out/나란히보기_파츠판/왕비님_나란히보기_파츠판.html', safe='/:'); PORT = 9377
pr = subprocess.Popen(['C:/Program Files/Google/Chrome/Application/chrome.exe', '--headless=new', f'--user-data-dir={T}/chr5', f'--remote-debugging-port={PORT}', '--window-size=1600,1000', '--hide-scrollbars', 'about:blank'], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
async def main():
    for _ in range(40):
        try: L = json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json')); break
        except Exception: time.sleep(.25)
    async with websockets.connect(next(x for x in L if x['type'] == 'page')['webSocketDebuggerUrl'], max_size=2 ** 28) as w:
        i = 0; log = []
        async def c(m, **p):
            nonlocal i; i += 1; k = i; await w.send(json.dumps(dict(id=k, method=m, params=p)))
            while True:
                r = json.loads(await w.recv())
                if r.get('id') == k: return r.get('result', r)
                if r.get('method') in ('Runtime.exceptionThrown', 'Runtime.consoleAPICalled', 'Log.entryAdded'): log.append(json.dumps(r['params'], ensure_ascii=False)[:400])
        ev = lambda s: c('Runtime.evaluate', expression=s, awaitPromise=True, returnByValue=True)
        for d in ('Runtime', 'Log', 'Page'): await c(d + '.enable')
        await c('Page.navigate', url=U); t = time.time(); r = None
        while time.time() - t < 40:
            await asyncio.sleep(.5); r = (await ev('window.READY?JSON.stringify(READY):""')).get('result', {}).get('value')
            if r: break
        print('여는 시간', round(time.time() - t, 1), r); print('\n'.join(log[:6])); print((await ev("document.getElementById('msg')?.textContent||''")).get('result', {}).get('value')); print((await ev("(()=>{const g=document.createElement('canvas').getContext('webgl2'),e=g.getExtension('WEBGL_debug_renderer_info');return g.getParameter(e.UNMASKED_RENDERER_WEBGL)})()")).get('result', {}).get('value'))
        if 'rec' in sys.argv:
            import math; sys.argv.remove('rec'); await c('Emulation.setDeviceMetricsOverride', width=1280, height=900, deviceScaleFactor=1, mobile=False); F = pathlib.Path(T + '/fr'); F.mkdir(exist_ok=True); A_ = [(360 * k / 200, 'false') for k in range(200)] + [(55 * math.sin(2 * math.pi * k / 150), 'true') for k in range(150)]
            for k, (a, g) in enumerate(A_): await ev(f'SHOT({a:.3f},{g})'); s = await c('Page.captureScreenshot', format='jpeg', quality=94); (F / f'{k:04d}.jpg').write_bytes(base64.b64decode(s['data']))
            print('영상 장수', len(A_), round(time.time() - t, 1))
        for n, js in [a.split('=', 1) for a in sys.argv[1:]]:
            await ev(js); await asyncio.sleep(.6); s = await c('Page.captureScreenshot', format='png'); pathlib.Path(f'{R}/work/p/vs_{n}.png').write_bytes(base64.b64decode(s['data']))
        print('초당 화면', (await ev("new Promise(r=>{let n=0,t=performance.now();(function f(){n++;performance.now()-t<1500?requestAnimationFrame(f):r(n/1.5)})()})")).get('result', {}).get('value'))
try: asyncio.run(main())
finally: pr.terminate()
