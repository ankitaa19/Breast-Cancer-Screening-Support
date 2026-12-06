#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../backend"
source ../.venv/bin/activate 2>/dev/null || true
exec python -m uvicorn app.main:app --port 8000
