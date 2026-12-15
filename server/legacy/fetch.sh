#!/bin/sh
# Refresh the read-only snapshots the import needs (run on Dev). Nothing on Training is written.
#   old API answers, the side experiments' results and weights, and what only the old code can compute from them.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
IN=${QUORIDOR_NEXT_DATA:-$HOME/quoridor-next-data}/imports
API=${OLD_API:-http://192.168.68.102:8790/api/v1}
TRAINING=${TRAINING:-jihua@192.168.68.88:/home/jihua}
IMAGE=${OLD_IMAGE:-quoridor-main:cfe9cc5}
mkdir -p "$IN/old-api" "$IN/bignet" "$IN/capacity" "$IN/analysis/out"
for p in models research/runs jobs ladder experiments; do
  f=$IN/old-api/$(echo $p | tr / -).json
  curl -sf -m 300 -o "$f.part" "$API/$p" && mv "$f.part" "$f"
done
pull() { nice rsync -a --bwlimit=40000 "$@"; }
pull --exclude=/data/ "$TRAINING/bignet-20261213/" "$IN/bignet/"
pull "$TRAINING/quoridor-builds/capacity/" "$IN/capacity/"
pull --include='play.jsonl' --include='lock-*.jsonl' --exclude='*' "$TRAINING/analysis-20261213/out/" "$IN/analysis/out/"
old() { docker run --rm --network none --cpus 2 -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$IN:/in:ro" -v "$IN:/out" -v "$HERE:/tools:ro" --entrypoint python "$IMAGE" "/tools/$@"; }
old side_weights.py
[ -f "$IN/side-openings.json" ] || old side_openings.py
[ -f "$IN/side-test-openings.json" ] || old side_openings.py test
