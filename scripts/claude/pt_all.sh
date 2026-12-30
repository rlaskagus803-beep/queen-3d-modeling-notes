# 마지막 면 수로 파츠를 굽는다
cd /d/ai-tools/queen-local3d-1229; F='뺌|끝|겹침|배우|바로|면|Err|line'
CULL=dark bash scripts/pt.sh flegs_11 flegs 4000 2048 3 0 --shade 0 | grep -E "$F"
SRC=work/f/fbun_11_solid.npz CULL=cullx bash scripts/pt.sh fbun_11 fbun 5500 2048 6 0 flb --shade .6 --side .4 --face .4 | grep -E "$F"
CULL=cull bash scripts/pt.sh fhair_11 fhair 22000 4096 3 0 --side .4 | grep -E "$F"
CULL=cullt bash scripts/pt.sh fboot_11 fboot 5500 4096 2 0 --shade .5 | grep -E "$F"
bash scripts/pt.sh fsleeve_11 fsleeve 3500 2048 4 8 --in .05,.045,.05 --shade .5 | grep -E "$F"
bash scripts/pt.sh flapel_11 flapel 4500 2048 6 10 --shade .3 | grep -E "$F"
bash scripts/pt.sh fcoat_11 fcoat 11500 4096 6 11 --in .30,.05,.075 --lam 16 --side .45 --shade .3 | grep -E "$F"
CULL=cullb bash scripts/pt.sh ftop_11 ftop 12000 4096 3 0 --shade .5 | grep -E "$F"
