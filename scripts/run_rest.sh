#!/usr/bin/env bash
# run_rest.sh -- everything after the validation campaign:
# scaling campaign, post-processing, figures, ParaView renders, PDF report.
#   bash scripts/run_rest.sh            (log: results/rest.log if launched with nohup)
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "1/5 scaling campaign"
NREP=${NREP:-5} scripts/run_campaign.sh scaling
log "2/5 post-processing"
python3 scripts/postprocess.py
python3 scripts/scaling.py
python3 scripts/make_tables.py
log "3/5 ParaView renders"
pvbatch scripts/paraview_render.py \
  || LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a -s "-screen 0 1600x1200x24 +extension GLX" \
       pvbatch scripts/paraview_render.py
log "4/5 LaTeX report"
cd report
pdflatex -interaction=nonstopmode rapport > /dev/null || true
pdflatex -interaction=nonstopmode rapport > /dev/null || true
grep -E "^!" rapport.log && log "LaTeX errors above" || true
cd ..
log "5/5 ALL DONE -> report/rapport.pdf"
