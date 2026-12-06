#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../frontend"
if [ "${1:-}" = "dev" ]; then exec npm run dev; fi
[ -d .next ] || npm run build
exec npm run start
