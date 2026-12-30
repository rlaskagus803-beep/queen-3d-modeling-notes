"""v3 1단계: 처음 뽑은 닫힌 모형을 그대로 쓰되, v2에서 원화에 맞추려고 옮긴 만큼(매끈하게 다듬은 이동량)만 옮긴다.
그러면 지워졌던 다리 뒤, 옷 안쪽, 머리 속까지 모두 살아 있다. 결과: work/v3/w_*.npz (v,f,c,g)"""
import json, sys, pickle, time, numpy as np, scipy.ndimage as N; sys.path.insert(0, 'scripts'); sys.dont_write_bytecode = True; import glb
PRV = json.load(open('scripts/v3.json')); A = json.load(open('work/p/asm.json')); Q = pickle.load(open('work/p/queen2.pkl', 'rb')); RAW = dict(body7='pixalmv_body_7', torso='pixalmv_torso_42', hairA='pixalmv_hairA_42', hairB='pixalmv_hairB_42', bun='pixalmv_bun_42'); NM = dict(body7='Body', torso='Torso', bun='Bun_L')
SG = dict(body7=(10, 26, 80), torso=(9, 24, 70), hairA=(8, 20, 60), hairB=(34, 70, 140))
def pairs(n):
    """v2의 면은 그림 자리(UV)가 줄이기 전과 같다. 그걸로 옮기기 전과 뒤의 짝을 찾는다"""
    L = np.load(f'work/p/{n}_low.npz'); p = Q[NM.get(n, n)]; k = lambda u: np.ascontiguousarray(np.round(u.reshape(-1, 6) * 65536).astype('i4')).view('V24').ravel(); a, b = k(np.asarray(L['uv'])), k(np.asarray(p['uv'])); o = np.argsort(a); i = np.searchsorted(a[o], b).clip(0, len(a) - 1); j = o[i]; ok = a[j] == b; lo = L['f'][j[ok]].ravel(); hi = np.asarray(p['f'])[ok].ravel(); u, ix = np.unique(hi, return_index=True); print(n, '짝을 찾은 면', ok.mean().round(3), '점', len(u)); return L['v'][lo[ix]].astype(float), p['v'][u]
for n in sys.argv[1:] or RAW:
    t = time.time(); v, f, c, _ = glb.load(f'work/{RAW[n]}_1536.glb'); a, b = pairs(n); r0 = v
    if n == 'bun':
        M = np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)[0]; e = np.c_[a, np.ones(len(a))] @ M - b; print('  맞춤 오차', np.abs(e).max().round(3)); w = np.c_[v, np.ones(len(v))] @ M
    else:
        s, o = np.array(A[n][0]), np.array(A[n][1]); v = v * s + o; r0 = v; a = a * s + o; D = b - a; h = 4.; lo = v.min(0) - 12; dm = ((v.max(0) + 12 - lo) / h).astype(int) + 2; ix = tuple(np.round((a - lo) / h).astype(int).T); W = np.zeros(dm, 'f4'); np.add.at(W, ix, 1); G = [np.zeros(dm, 'f4') for _ in range(3)]; [np.add.at(G[i], ix, D[:, i]) for i in range(3)]; F = None
        for q in SG[n][::-1]:  # 넓은 것부터 좁은 것으로: 자료가 있는 곳은 좁은 평균, 없는 곳은 넓은 평균
            g = lambda x: N.gaussian_filter(x, q / h, truncate=3, mode='constant'); w_ = g(W); m = [g(x) / np.maximum(w_, 1e-9) for x in G]
            if F is None: r = N.gaussian_filter(W, 200 / h, truncate=2, mode='constant'); F = [np.where(w_ > 1e-7, m[i], np.average(D[:, i])) for i in range(3)]
            else: al = np.clip(w_ / (.35 * np.median(w_[ix])), 0, 1); al = al * al * (3 - 2 * al); F = [F[i] * (1 - al) + m[i] * al for i in range(3)]
        def top(p, d):  # 뒷머리 윗부분은 v2에서 한쪽만 크게 끌려 내려갔다. 처음 자리를 지키고 옆으로만 고르게 넓힌다
            if n != 'hairB': return d
            t = np.clip((p[:, 2] + 330) / 110, 0, 1)[:, None]; t = t * t * (3 - 2 * t); m_ = PRV['hairB_mid']; q = np.stack([np.sign(p[:, 0] - m_) * PRV['hairB_wide'] * np.clip(np.abs(p[:, 0] - m_) / 70, 0, 1) * np.clip((-60 - p[:, 2]) / 80, 0, 1), np.full(len(p), PRV['hairB_y']), np.zeros(len(p))], 1); return d * (1 - t) + q * t
        sm0 = lambda p: np.stack([N.map_coordinates(F[i], ((p - lo) / h).T, order=1, mode='nearest') for i in range(3)], 1); sm = lambda p: top(p, sm0(p)); w = v + sm(v); e = np.linalg.norm(a + sm(a) - b, axis=1); print('  옮긴 양', np.linalg.norm(D, axis=1).mean().round(1), '매끈하게 해서 생긴 차이', np.quantile(e, [.5, .9, .99]).round(2))
    np.savez(f'work/v3/w_{n}.npz', v=w.astype('f4'), f=f, c=np.c_[c[:, :3], r0, np.ones(len(v))].astype('f4')  # 색 3칸, 처음 자리 3칸, v2 그림을 옮겨도 되는지 1칸
             ); print('  범위', w.min(0).round(), w.max(0).round(), round(time.time() - t, 1), flush=True)
