"""Training start positions mined from recorded Arena (Elo ladder and gate) games.

A purely random prefix (uniform length, 70% pawn moves, otherwise a uniform random wall) rarely reaches the
positions strong play produces: walls placed to cut a path, a pawn walled in near its own goal line, an
endgame race. Recorded Arena games between competent agents do reach them. This module picks mid-game
positions from those games, to be used ONLY as starting positions (``alphazero.start_positions``); every move
and every target from there on comes from the training run's own play and search.

Evaluation must stay clean, so a game is skipped when its opening belongs to a protected gate book (by default
calib-v1, the ladder, and gate-v4-d2d3, the confirmation gate), and control blocks (the standard opening, which
every gate plays) are skipped too. Games involving weak agents (uniform random, Greedy, Minimax D1) are skipped,
and at least one player must be a strong one (Minimax D2/D3, the frozen D2 policy, or a search agent).

Each candidate position is tagged:

* ``barrier``: the move just played was a wall that lengthened the opponent's shortest path by at least
  ``barrier_gain`` more than the mover's own, or a player's shortest path is at least ``detour`` longer than
  its straight-line distance to goal (the human goal-line barrier of play bb6b8710 is such a position);
* ``upset``: a neural agent lost this game to a Minimax agent, the positions where its judgement failed;
* ``plain``: neither.

Up to ``per_game`` positions are drawn from each game with weights favouring barrier and upset positions,
then ``limit`` uniformly overall after deduplication by board symmetry. The output is a JSON file whose
SHA-256 a training config pins.

    python -m agent_system.training.dqn.start_positions --data-root ~/quoridor-data --limit 20000 \\
        --output ~/quoridor-data/start-positions/elo-v1.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import glob
import gzip
import hashlib
import json
import os
from pathlib import Path
import random

WEAK = frozenset({"random_legal", "greedy", "minimax_d1"})
STRONG_BASELINES = frozenset({"minimax_d2", "minimax_d2_ties", "minimax_d3", "frozen_d2_policy"})
SEARCH_MARKERS = ("puct", "mcts", "gumbel")
PROTECTED_GATES = ("calib-v1", "gate-v4-d2d3")
WEIGHTS = {"barrier": 3., "upset": 2., "plain": 1.}


def strong(agent: str) -> bool:
    return agent in STRONG_BASELINES or any(m in agent.lower() for m in SEARCH_MARKERS)


def neural(agent: str) -> bool:
    return not agent.startswith("minimax") and agent not in WEAK


def protected_hashes(gates=PROTECTED_GATES) -> dict:
    """{gate id: set of opening state hashes} of the protected gate books."""
    from agent_system.evaluation.arena.books import load_gate
    out = {}
    for identifier in gates:
        gate = load_gate(identifier)
        book = json.loads(Path(gate["book"]).read_text())
        out[identifier] = {o["state_hash"] for o in book["book"]}
    return out


def arena_runs(data_root) -> list[Path]:
    """Every recorded Arena run under the data root, one per distinct set of blocks (Job runs keep copies)."""
    found = sorted(set(glob.glob(f"{data_root}/arena/*/manifest.json")) |
                   set(glob.glob(f"{data_root}/jobs/runs/*/arena/manifest.json")))
    return [Path(m).parent for m in found]


def _path_lengths(state, engine):
    from quoridor_engine import Player, calculation
    return (calculation.shortest_path_len(state, Player.P1, engine.topology),
            calculation.shortest_path_len(state, Player.P2, engine.topology))


def _straight(state):
    from quoridor_engine import Player
    return (8 - state.pawn_pos(Player.P1)[1], state.pawn_pos(Player.P2)[1])


def game_candidates(game, opening, *, min_ply=8, tail=2, barrier_gain=2, detour=6):
    """(ply, state, tags) for the non-terminal positions of one recorded game, replayed by the Rust engine
    from the opening book state (an illegal recorded action raises)."""
    from agent_system.analysis.state import ENGINE, Move
    from agent_system.evaluation.arena.agents.scorers import _build_state
    seats = {1: game["p1"], 2: game["p2"]}
    winner = game.get("winner")
    upset = winner is not None and str(winner).startswith("minimax") and any(
        neural(seats[s]) and seats[s] != winner for s in (1, 2))
    out, previous = [], None
    count = len(game["actions"])
    state = _build_state(opening["state"])
    for ply, action in enumerate(game["actions"]):
        lengths = _path_lengths(state, ENGINE)
        gain = None
        if previous is not None and previous[1]["type"] != "pawn":
            mover, before = previous[1]["player"], previous[0]
            gain = (lengths[2 - mover] - before[2 - mover]) - (lengths[mover - 1] - before[mover - 1])
        previous = (lengths, action)
        if min_ply <= ply <= count - tail and min(lengths) >= 2 and not ENGINE.is_game_over(state):
            straight = _straight(state)
            tags = []
            if (gain is not None and gain >= barrier_gain) or \
                    max(lengths[0] - straight[0], lengths[1] - straight[1]) >= detour:
                tags.append("barrier")
            if upset:
                tags.append("upset")
            out.append((ply, state, tags or ["plain"]))
        state = ENGINE.apply_action(state, Move(**action).engine_action())
    return out


def weight(tags) -> float:
    return max(WEIGHTS[t] for t in tags)


def _keyed(rng, w):
    """Efraimidis-Spirakis key: the top-k keys are a weighted sample without replacement."""
    return rng.random() ** (1. / w)


def _mine_blocks(task):
    """One worker: sampled candidate items from a slice of one run's blocks, plus skip counts."""
    run, paths, blocked, options, seed = task
    from agent_system.analysis.state import to_position
    from .demonstrations import symmetry_key
    from .policy_research import observation
    rng = random.Random(seed)
    manifest = json.loads((Path(run) / "manifest.json").read_text())
    book = {o["id"]: o for o in manifest["book"]}
    items, skipped = [], Counter()
    for path in paths:
        with gzip.open(path, "rt") as stream:
            block = json.load(stream)
        if block.get("control") or block["opening_id"] < 0:
            skipped["control_block"] += 1
            continue
        if block["opening_hash"] in blocked:
            skipped["protected_opening"] += 1
            continue
        pair = {block["a"], block["b"]}
        if pair & WEAK or not any(strong(a) for a in pair):
            skipped["weak_block"] += 1
            continue
        identity = block.get("block_id") or Path(path).name.split(".")[0]
        for index, game in enumerate(block["games"]):
            if game.get("error"):
                skipped["error_game"] += 1
                continue
            candidates = game_candidates(game, book[block["opening_id"]], min_ply=options["min_ply"],
                                         barrier_gain=options["barrier_gain"], detour=options["detour"])
            ranked = sorted(candidates, key=lambda c: _keyed(rng, weight(c[2])), reverse=True)
            for ply, state, tags in ranked[:options["per_game"]]:
                items.append({"key": symmetry_key(observation(state)), "position": to_position(state), "tags": tags,
                              "weight": weight(tags),
                              "source": {"run": Path(run).name, "block": identity, "game": index, "ply": ply,
                                         "p1": game["p1"], "p2": game["p2"], "winner": game.get("winner")}})
            skipped["games_used"] += 1
    return Path(run).name, items, skipped


def mine(runs, *, protected=None, limit=20000, per_game=4, seed=2026121301, min_ply=8, barrier_gain=2, detour=6,
         workers=1, chunk=500, progress=print):
    """Mined start positions (JSON-ready report). Runs with the same name (a Job run and its copy under
    ``arena/``) are read once."""
    import heapq
    from concurrent.futures import ProcessPoolExecutor
    protected = protected_hashes() if protected is None else protected
    blocked = frozenset(set().union(*protected.values())) if protected else frozenset()
    options = dict(min_ply=min_ply, per_game=per_game, barrier_gain=barrier_gain, detour=detour)
    names, tasks = set(), []
    for run in runs:
        if Path(run).name in names:
            continue
        names.add(Path(run).name)
        paths = sorted(str(p) for p in (Path(run) / "blocks").glob("*.json.gz"))
        for i in range(0, len(paths), chunk):
            tasks.append((str(run), paths[i:i + chunk], blocked, options, f"{seed}-{Path(run).name}-{i}"))
    rng = random.Random(seed)
    heap, seen, skipped, per_run, pool_tags = [], set(), Counter(), Counter(), Counter()
    pool_size = 0

    def absorb(result):
        nonlocal pool_size
        name, items, counts = result
        skipped.update(counts)
        for item in items:
            if item["key"] in seen:
                skipped["duplicate_position"] += 1
                continue
            seen.add(item["key"])
            pool_size += 1
            per_run[name] += 1
            pool_tags.update(item["tags"])
            # The per-game draw already favours barrier and upset positions; the overall draw is uniform.
            entry = (rng.random(), pool_size, item)
            if len(heap) < limit:
                heapq.heappush(heap, entry)
            elif entry[0] > heap[0][0]:
                heapq.heapreplace(heap, entry)

    if workers > 1:
        with ProcessPoolExecutor(workers) as executor:
            for done, result in enumerate(executor.map(_mine_blocks, tasks), 1):
                absorb(result)
                if done % 20 == 0 or done == len(tasks):
                    progress(f"{done}/{len(tasks)} chunks, pool {pool_size}")
    else:
        for result in map(_mine_blocks, tasks):
            absorb(result)
    chosen = sorted((it for _, _, it in heap), key=lambda it: (it["source"]["run"], it["source"]["block"],
                                                                it["source"]["game"], it["source"]["ply"]))
    tags = Counter(t for it in chosen for t in it["tags"])
    return {"schema": 1,
            "recipe": {"limit": limit, "per_game": per_game, "seed": seed, "min_ply": min_ply,
                       "barrier_gain": barrier_gain, "detour": detour, "weights": WEIGHTS,
                       "weak": sorted(WEAK), "strong_baselines": sorted(STRONG_BASELINES)},
            "protected": {g: len(h) for g, h in (protected or {}).items()},
            "skipped": dict(skipped), "sources": [{"run": n, "pool_positions": per_run[n]} for n in sorted(names)],
            "pool": pool_size, "pool_tags": dict(pool_tags), "tags": dict(tags),
            "positions": [{k: it[k] for k in ("position", "tags", "source")} for it in chosen]}


def load_start_positions(path, sha256):
    """The positions of a mined file, after checking its pinned SHA-256."""
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha256:
        raise ValueError(f"{path} hashes to {actual}, not the pinned {sha256}")
    positions = [p["position"] for p in json.loads(data)["positions"]]
    if not positions:
        raise ValueError(f"{path} holds no start positions")
    return positions


def start_state(position):
    """The engine state of a mined position; refuses terminal or malformed ones."""
    from agent_system.analysis.state import ENGINE, Position, build_state
    state = build_state(Position(**position))
    if ENGINE.is_game_over(state):
        raise ValueError("A start position must not be terminal")
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-root", default=os.path.expanduser("~/quoridor-data"))
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--per-game", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026121301)
    parser.add_argument("--min-ply", type=int, default=8)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--protect", default=",".join(PROTECTED_GATES), help="comma-separated protected gate ids")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    report = mine(arena_runs(args.data_root), protected=protected_hashes(tuple(filter(None, args.protect.split(",")))),
                  limit=args.limit, per_game=args.per_game, seed=args.seed, min_ply=args.min_ply,
                  workers=args.workers)
    target = Path(args.output)
    if target.exists():
        raise SystemExit(f"{target} exists; mined files are never rewritten")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, sort_keys=True).encode()
    target.write_bytes(data)
    target.chmod(0o444)
    print(json.dumps({"output": str(target), "sha256": hashlib.sha256(data).hexdigest(), "positions": len(report["positions"]),
                      "pool": report["pool"], "pool_tags": report["pool_tags"], "tags": report["tags"],
                      "skipped": report["skipped"]}))


if __name__ == "__main__":
    main()
