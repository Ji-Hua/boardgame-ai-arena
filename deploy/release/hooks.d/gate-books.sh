# Standing hook: publish the opening books of gate protocols with a recipe (write-once; must match the protocol SHA).
(cd "$SRC" && PYTHONPATH="$SRC:$SRC/backend-server:$SRC/engine" /home/jihua/quoridor-runtime/python/bin/python \
  -m agent_system.evaluation.arena.books --data-root /home/jihua/quoridor-data)
