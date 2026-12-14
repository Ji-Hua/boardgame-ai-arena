"""Openings of the side-experiment games (number i = generator seed 2026121399 + i). Uses the old generator and the Rust engine."""
import json
from agent_system.evaluation.arena.matrix import make_openings

json.dump([dict(make_openings(1, 2026121399 + i)[0], id=i) for i in range(700)], open('/out/side-openings.json', 'w'))
