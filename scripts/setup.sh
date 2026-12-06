#!/usr/bin/env bash
# One-time setup: Python venv, dependencies, trained models, frontend packages.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3.12}; command -v "$PY" >/dev/null || PY=python3
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
if [ ! -f backend/models/metadata.json ]; then (cd backend && python -m src.train); fi
(cd frontend && npm install)
echo "Setup complete. Start with scripts/run_backend.sh and scripts/run_frontend.sh"
