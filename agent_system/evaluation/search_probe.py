"""Root search on a strong reference opponent's positions: does a search find the strong moves its policy ranks low?

Positions are the deterministic reference opponent's own decisions (default Minimax D3) in the recorded games of
finished ``run_arena_matrix`` Jobs, rebuilt by replaying the wire actions with the Rust engine
(``play_diagnosis.replay``); path lengths come from ``quoridor_engine.calculation``. Two position sets:

* ``key_walls``: the reference placed a wall that gains at least ``min_gain`` in the shortest-path race
  (opponent path growth minus own path growth);
* ``all``: every reference decision.

Each distinct position counts once; a set is a seeded sample of at most ``positions``. The reference's moves are
expert reference actions, not proven optimal moves. For every model (prior and value fixed) and search setting
(none = policy argmax, PUCT or Gumbel at a simulation budget) the report separates three stages, each grouped by
the prior rank of the reference move:

* discovery (``visited``): the root visits the reference move at least once;
* evaluation, on discovered positions only: the search's Q for the reference move (mean backed-up value, from
  the player to move) is competitive, i.e. within ``Q_MARGIN`` of the best Q among visited root actions
  (``q_competitive``), or the best (``q_best``); ``q_gap_median`` is that best Q minus its Q;
* selection (``match``): the search plays the reference move; ``match_given_visited`` conditions on discovery.

It also gives the race gain of the move actually chosen, how many root actions were visited and the time per search.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np

from agent_system.evaluation.play_diagnosis import RANKS, load_gate, path_lengths, rank_bucket, replay, wall_gain

VERSION = 2
Q_MARGIN = 0.1  # "competitive" Q: within this of the best visited root Q (values lie in [-1, 1])
ALGORITHMS = ("none", "puct", "gumbel")


def collect(runs, agents, reference, min_gain, positions, seed):
    """{set name: [(serialized state, reference action id, reference race gain)]}, each a seeded sample."""
    from agent_system.games.quoridor import Quoridor
    from agent_system.training.dqn.action_space import encode_engine_action
    from backend.adapters.engine_adapter import _action_to_engine
    quoridor = Quoridor()
    engine = quoridor.engine
    rows, seen, spec = {"key_walls": [], "all": []}, set(), None
    for run in runs:
        manifest, book, blocks = load_gate(run)
        specs = {a["id"]: a for a in manifest["roster"]["agents"]}
        if reference not in specs or not specs[reference].get("deterministic", False):
            raise ValueError(f"{Path(run).name} has no deterministic {reference}")
        spec = spec or specs[reference]
        if specs[reference] != spec:
            raise ValueError("The reference opponent differs between gate runs")
        for block in blocks:
            pair = {block["a"], block["b"]}
            if block["control"] or reference not in pair or not pair - {reference} <= set(agents):
                continue
            for game in block["games"]:
                seats = {1: game["p1"], 2: game["p2"]}
                for _, seat, state, action in replay(game, book[block["opening_id"]], quoridor):
                    if seats[seat] != reference:
                        continue
                    serialized = quoridor.serialize(state)
                    digest = hashlib.sha256(json.dumps(serialized, sort_keys=True).encode()).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    action_id = encode_engine_action(_action_to_engine(action))
                    gain = wall_gain(path_lengths(state, engine), path_lengths(quoridor.apply(state, action_id), engine), seat)
                    row = (serialized, action_id, gain)
                    rows["all"].append(row)
                    if action["type"] != "pawn" and gain >= min_gain:
                        rows["key_walls"].append(row)
    for name, items in rows.items():
        items.sort(key=lambda r: hashlib.sha256(json.dumps(r[0], sort_keys=True).encode()).hexdigest())
        random.Random(seed).shuffle(items)
        rows[name] = items[:positions]
    return rows


def _evaluator(path, value):
    import torch
    from agent_system.runtime.search.puct import PathValueEvaluator, TorchEvaluator
    from agent_system.training.dqn.checkpoint import load_checkpoint
    torch.set_num_threads(1)
    network = load_checkpoint(path).network.eval()
    return TorchEvaluator(network) if value == "network" else PathValueEvaluator(network, value)


def run_setting(task):
    """One (model, search) over every position set: per-position records."""
    from agent_system.evaluation.arena.agents.mcts_scorer import decision_rng
    from agent_system.games.quoridor import Quoridor
    from agent_system.runtime.search.gumbel import GumbelConfig, gumbel_search_batch
    from agent_system.runtime.search.puct import Node, SearchConfig, search_batch
    from agent_system.training.dqn.action_space import PAWN_ID_END
    from quoridor_engine import Player
    model, path, value, search, sets, batch = task
    quoridor = Quoridor()
    engine = quoridor.engine
    evaluator = _evaluator(path, value)
    algorithm, simulations = search["algorithm"], search.get("simulations", 0)
    out = {}
    for name, rows in sets.items():
        records = []
        for start in range(0, len(rows), batch):
            chunk = rows[start:start + batch]
            states = [quoridor.restore(r[0]) for r in chunk]
            began = time.perf_counter()
            if algorithm == "none":
                roots = [Node(s, engine) for s in states]
                for node, (prior, v) in zip(roots, evaluator(roots)):
                    node.expand(prior, v)
                chosen = [int(n.ids[int(np.argmax(n.prior))]) for n in roots]
                ranked = [[int(n.ids[i]) for i in np.lexsort((n.ids, -n.prior))] for n in roots]
            elif algorithm == "puct":
                results = search_batch(states, evaluator, SearchConfig(simulations=simulations), engine=engine)
            else:
                config = GumbelConfig(simulations=simulations, **{k: search[k] for k in ("max_considered", "gumbel_scale") if k in search})
                results = gumbel_search_batch(states, evaluator, config, engine=engine,
                                              rngs=[decision_rng(s, search.get("seed", 0)) for s in states])
            if algorithm != "none":
                roots = [r.root for r in results]
                chosen = [r.action_id for r in results]
                ranked = [[int(r.root.ids[i]) for i in r.ranked_indices] for r in results]
            seconds = (time.perf_counter() - began) / len(chunk)
            for row, state, root, action, order in zip(chunk, states, roots, chosen, ranked):
                _, reference, reference_gain = row
                prior_order = [int(root.ids[i]) for i in np.lexsort((root.ids, -root.prior))]
                index = int(np.nonzero(root.ids == reference)[0][0])
                seat = 1 if state.current_player == Player.P1 else 2
                gain = wall_gain(path_lengths(state, engine), path_lengths(quoridor.apply(state, action), engine), seat)
                evaluated = {}
                if algorithm != "none" and root.visits[index] > 0:
                    q, seen_ = root.q(), root.visits > 0
                    best = float(q[seen_].max())
                    evaluated = {"q_gap": best - float(q[index]),
                                 "q_rank": int((q[seen_] > q[index]).sum()) + 1}
                records.append({**evaluated, "prior_rank": prior_order.index(reference) + 1, "search_rank": order.index(reference) + 1,
                                "match": action == reference, "visited": bool(root.visits[index] > 0) if algorithm != "none" else action == reference,
                                "chosen_wall": action >= PAWN_ID_END, "chosen_gain": gain, "reference_gain": reference_gain,
                                "visited_actions": int((root.visits > 0).sum()), "legal_actions": len(root.ids),
                                "seconds": seconds})
        out[name] = records
    return model, search, out


def _summary(records):
    n = len(records)
    if not n:
        return {"positions": 0}
    mean = lambda key: sum(float(r[key]) for r in records) / n
    found = [r for r in records if "q_gap" in r]
    visited = [r for r in records if r["visited"]]
    evaluation = {"discovered": len(found),
                  "q_competitive": sum(r["q_gap"] <= Q_MARGIN for r in found) / len(found) if found else None,
                  "q_best": sum(r["q_rank"] == 1 for r in found) / len(found) if found else None,
                  "q_gap_median": statistics.median(r["q_gap"] for r in found) if found else None,
                  "match_given_visited": sum(r["match"] for r in visited) / len(visited) if visited else None}
    return {"positions": n, "match": mean("match"), "visited": mean("visited"), **evaluation, "chosen_wall": mean("chosen_wall"),
            "chosen_gain_mean": mean("chosen_gain"),
            "chosen_gain_ge_reference": sum(r["chosen_gain"] >= r["reference_gain"] for r in records) / n,
            "search_rank_median": statistics.median(r["search_rank"] for r in records),
            "visited_actions_mean": mean("visited_actions"), "ms_per_search": 1000 * mean("seconds")}


def label(search):
    return "argmax" if search["algorithm"] == "none" else f"{search['algorithm']}{search['simulations']}"


def evaluate(runs, agents, models, searches, reference="minimax_d3", positions=600, min_gain=2, seed=0,
             value="network", workers=1, batch=16, progress=print):
    """``models``: {name: checkpoint path}; ``searches``: [{"algorithm": none|puct|gumbel, "simulations"?, ...}]."""
    for search in searches:
        if search.get("algorithm") not in ALGORITHMS or (search["algorithm"] != "none" and int(search.get("simulations", 0)) < 1):
            raise ValueError(f"Invalid search setting {search}")
    sets = collect(runs, agents, reference, min_gain, positions, seed)
    progress("positions: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))
    tasks = [(name, str(path), value, search, sets, batch) for name, path in models.items() for search in searches]
    # Largest budgets first so the pool finishes evenly.
    tasks.sort(key=lambda t: -t[3].get("simulations", 0))
    results = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for model, search, out in pool.map(run_setting, tasks):
            results.append((model, search, out))
            progress(f"{model} {label(search)}: key-wall match {_summary(out['key_walls']).get('match')}")
    rows = []
    for model, search, out in sorted(results, key=lambda r: (list(models).index(r[0]), searches.index(r[1]))):
        for name, records in out.items():
            buckets = defaultdict(list)
            for r in records:
                buckets[rank_bucket(r["prior_rank"])].append(r)
            rows.append({"model": model, "search": label(search), "setting": search, "set": name, **_summary(records),
                         "by_prior_rank": {lab: _summary(buckets[lab]) for *_, lab in RANKS}})
    return {"version": VERSION, "reference": reference, "q_margin": Q_MARGIN, "agents": agents, "sources": [Path(r).name for r in runs],
            "min_gain": min_gain, "seed": seed, "positions": {k: len(v) for k, v in sets.items()},
            "prior_rank_buckets": [lab for *_, lab in RANKS], "rows": rows}
