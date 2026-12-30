# 조립(이어 맞추기 n번) -> 색 맞추기: go.sh n
set -o pipefail
cd /d/ai-tools/queen-local3d-1229; P=/c/Users/USER/AppData/Local/Programs/Python/Python312/python.exe; unset QP
for i in $(seq 1 ${1:-0}); do bash scripts/fit2.sh 이어 > work/p/_log_fit.txt || { cat work/p/_log_fit.txt; exit 1; }; tail -1 work/p/_log_fit.txt; cp work/p/gw_new.npz work/p/gw.npz; done
bash scripts/fit2.sh 이어 > work/p/_log_fit.txt || exit 1; tail -1 work/p/_log_fit.txt; $P -X utf8 -B scripts/grade.py .8 | tail -1
