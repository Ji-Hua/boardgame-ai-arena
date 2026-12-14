#!/usr/bin/env bash
# Build the committed HEAD and run it on this machine (Dev, port 8890). With a version: go back to that built version.
#   deploy/lab/release.sh            deploy/lab/release.sh 1a2b3c4
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
before=$(docker inspect -f '{{index .Config.Image}}' quoridor-next 2>/dev/null || true)
if [[ $# -eq 1 ]]; then
  VERSION=$1; docker image inspect "quoridor-next:$VERSION" >/dev/null
else
  [[ -z $(git status --porcelain) ]] || { echo 'Commit first: only committed code is released.' >&2; exit 1; }
  VERSION=$(git rev-parse --short=7 HEAD)
  git archive HEAD | docker build --quiet -f deploy/lab/Dockerfile --build-arg VERSION="$VERSION" -t "quoridor-next:$VERSION" -
fi
export VERSION
docker compose -f deploy/lab/compose.yml up -d --wait --wait-timeout 90
curl -fsS http://127.0.0.1:8890/api/status | head -c 120; echo
# Keep the running version and the one before it.
docker images quoridor-next --format '{{.Repository}}:{{.Tag}}' | grep -vxF -e "quoridor-next:$VERSION" -e "${before:-none}" | xargs -r docker rmi
echo "Running quoridor-next:$VERSION; before: ${before:-nothing}"
