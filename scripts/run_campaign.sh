#!/usr/bin/env bash
# run_campaign.sh -- full, reproducible campaign.
#
#   ./run_campaign.sh [validation|scaling|all]   (default: all)
#
#   validation : Re in {100,400,1000} x N in {32,64,128,256}, both codes,
#                NP_VAL MPI ranks (default 2).
#   scaling    : fixed number of steps, P in {1,2,4,8} MPI ranks, both codes,
#                N in {256,512}; NREP repetitions, best time kept.
#
# Environment knobs: NP_VAL, NREP, MPIRUN, OMP_NUM_THREADS (forced to 1 for
# pure-MPI runs; the hybrid test sets it explicitly).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE=${1:-all}
NP_VAL=${NP_VAL:-2}
NREP=${NREP:-3}
export MPIRUN=${MPIRUN:-"mpirun --allow-run-as-root --oversubscribe --bind-to none"}
export OMP_NUM_THREADS=1
REYNOLDS="100 400 1000"
GRIDS="32 64 128 256"
declare -A TEND=([100]=30 [400]=50 [1000]=100)

make -C "$ROOT/solver" -s
BIN="$ROOT/solver/cavity"
mkdir -p "$ROOT/results/chorin" "$ROOT/results/scaling"
log() { echo "[$(date +%H:%M:%S)] $*"; }

validation() {
  for Re in $REYNOLDS; do for N in $GRIDS; do
    log "chorin   Re=$Re N=$N"
    $MPIRUN -np "$NP_VAL" "$BIN" -N "$N" -Re "$Re" -tol 1e-6 -tmax 400 \
        -out "$ROOT/results/chorin/Re${Re}_N${N}" -quiet
  done; done
  for N in $GRIDS; do for Re in $REYNOLDS; do
    log "icoFoam  Re=$Re N=$N"
    "$ROOT/openfoam/Allrun" "$Re" "$N" "$NP_VAL" "${TEND[$Re]}"
  done; done
}

scaling() {
  local out="$ROOT/results/scaling/timings.csv"
  echo "code,N,P,omp,steps,rep,wall_s,t_poisson_s,t_comm_s" > "$out"
  for N in 256 512; do
    if [[ $N -eq 256 ]]; then CS=2000; OS=200; else CS=500; OS=40; fi
    for P in 1 2 4 8; do for r in $(seq 1 "$NREP"); do
      log "scaling chorin N=$N P=$P rep=$r"
      d="$ROOT/results/scaling/chorin_N${N}_P${P}_r${r}"
      $MPIRUN -np "$P" "$BIN" -N "$N" -Re 1000 -steps "$CS" -out "$d" -quiet
      python3 -c "import json;j=json.load(open('$d/run.json'));print(f\"chorin,$N,$P,1,{j['steps']},$r,{j['wall_s']},{j['t_poisson_s']},{j['t_alltoall_s']}\")" >> "$out"
      log "scaling icoFoam N=$N P=$P rep=$r"
      "$ROOT/openfoam/Allrun" 1000 "$N" "$P" "" "$OS" > /dev/null
      c="$ROOT/openfoam/runs/Re1000_N${N}_np${P}_bench"
      python3 -c "import json;j=json.load(open('$c/run.json'));print(f\"icoFoam,$N,$P,1,{j['steps']},$r,{j['wall_s']},,\")" >> "$out"
    done; done
  done
  # hybrid MPI x OpenMP on the in-house code (2 cores: 1x2 vs 2x1)
  for cfg in "1 2" "2 1"; do set -- $cfg
    for r in $(seq 1 "$NREP"); do
      d="$ROOT/results/scaling/hybrid_P$1_T$2_r$r"
      OMP_NUM_THREADS=$2 $MPIRUN -np "$1" "$BIN" -N 512 -Re 1000 -steps 500 -out "$d" -quiet
      python3 -c "import json;j=json.load(open('$d/run.json'));print(f\"chorin-hybrid,512,$1,$2,{j['steps']},$r,{j['wall_s']},{j['t_poisson_s']},{j['t_alltoall_s']}\")" >> "$out"
    done
  done
  # Poisson ablation: Jacobi-PCG vs DCT, one converged case
  for m in cg dct; do
    d="$ROOT/results/scaling/poisson_${m}"
    $MPIRUN -np 2 "$BIN" -N 128 -Re 100 -tol 1e-6 -poisson "$m" -out "$d" -quiet
  done
}

case $MODE in
  validation) validation ;;
  scaling) scaling ;;
  all) validation; scaling ;;
esac
log "campaign '$MODE' finished"
