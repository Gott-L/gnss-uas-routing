#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results figures
for x in search mc; do g++ -std=c++17 -O3 -fPIC -shared src/$x.cpp -o $x.so; done
py=${PY:-python3}
run_script(){ echo "Running $1"; "$py" -u "src/$1.py"; }
if [[ "$1" == "full" ]]; then
 "$py" data/fetch.py
 run_script inputs
 bash src/spp.sh
 run_script tables
 run_script maps
 run_script urban
 run_script spatial
 run_script reference_audit
 run_script window_origins
 run_script diagnose_spp
 run_script zurich
elif [[ "$1" != "planning" ]]; then echo "Use bash run.sh planning or bash run.sh full"; exit 2
fi
"$py" src/ramps.py > results/ramps.txt
run_script routes
run_script marginal
run_script check
run_script diagnostic_pairs
run_script extra
if [[ "$1" == "full" ]]; then
 for x in dop sim rare stress report rank_ties continuous timing plot check_transfer zfigure; do run_script "$x"; done
fi
