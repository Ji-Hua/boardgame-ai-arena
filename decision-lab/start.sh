#!/usr/bin/env bash
set -euo pipefail
[ "${QUORIDOR_LEGACY_OK:-}" = 1 ] || { echo "refused: this repository is the rebuild copy; the old services run only from the original repository (docs/rebuild/README.md)" >&2; exit 1; }
LAB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${QUORIDOR_PYTHON:-$LAB_ROOT/.venv/bin/python}" -m uvicorn \
  agent_system.analysis.app:app --app-dir "$LAB_ROOT" \
  --host "${LAB_HOST:-127.0.0.1}" --port "${LAB_PORT:-8744}" "$@"
