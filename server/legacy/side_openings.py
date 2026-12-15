"""Openings of the side-experiment games (number i = generator seed 2026121399 + i). Uses the old generator and the Rust engine.
Numbers 0..699 choose models (side-openings.json); 5000..5699 are the untouched final test (side-test-openings.json)."""
import json
import sys
from agent_system.evaluation.arena.matrix import make_openings

first, name = (5000, 'side-test-openings') if sys.argv[1:] == ['test'] else (0, 'side-openings')
json.dump([dict(make_openings(1, 2026121399 + i)[0], id=i) for i in range(first, first + 700)], open(f'/out/{name}.json', 'w'))
