"""Why candidates lose to a reference opponent: a read-only diagnosis of recorded gate games.

Every position is rebuilt by replaying the recorded wire actions with the Rust engine from the gate's
opening book; path lengths come from ``quoridor_engine.calculation``. Three questions:

1. Wall usage: how often each side places walls (by game phase), how much a wall gains in the shortest-path
   race (opponent path growth minus own path growth), and how many walls a side still holds when it loses.
2. Prior quality: on the positions the reference opponent actually faced, where does each policy network rank
   the move the reference played, by phase and by move kind?
3. Choices: on a candidate's own positions, what would the reference have played, and how often do the two
   differ in kind (wall versus pawn)?
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

PHASES = ((0, 10, "0-9"), (10, 20, "10-19"), (20, 40, "20-39"), (40, 10 ** 9, "40+"))
RANKS = ((1, 1, "1"), (2, 3, "2-3"), (4, 10, "4-10"), (11, 30, "11-30"), (31, 10 ** 9, "31+"))


def phase(ply):
    return next(label for lo, hi, label in PHASES if lo <= ply < hi)


def rank_bucket(rank):
    return next(label for lo, hi, label in RANKS if lo <= rank <= hi)


def kind(action):
    return "pawn" if action["type"] == "pawn" else "wall"


def load_gate(run):
    """Manifest, opening book by id and every recorded game of one ``run_arena_matrix`` Job run."""
    arena = Path(run) / "arena"
    manifest = json.loads((arena / "manifest.json").read_text())
    book = {o["id"]: o for o in manifest["book"]}
    blocks = []
    for path in sorted((arena / "blocks").glob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            blocks.append(json.load(stream))
    return manifest, book, blocks


def replay(game, opening, quoridor):
    """(ply, seat, state before the action, wire action) for every recorded action, verified by the engine."""
    from backend.adapters.engine_adapter import _action_to_engine
    from agent_system.training.dqn.action_space import encode_engine_action
    state = quoridor.restore(opening["state"])
    for ply, action in enumerate(game["actions"]):
        yield ply, action["player"], state, action
        state = quoridor.apply(state, encode_engine_action(_action_to_engine(action)))


def path_lengths(state, engine):
    from quoridor_engine import Player, calculation
    return {seat: calculation.shortest_path_len(state, player, engine.topology)
            for seat, player in ((1, Player.P1), (2, Player.P2))}


def wall_gain(before, after, seat):
    """Opponent path growth minus own path growth caused by one action."""
    other = 3 - seat
    return (after[other] - before[other]) - (after[seat] - before[seat])


def _rate(n, d):
    return n / d if d else None


def _median(values):
    return statistics.median(values) if values else None


class PriorModel:
    """Masked policy logits of one checkpoint (output semantics must be policy logits)."""

    def __init__(self, name, path):
        import torch
        from agent_system.training.dqn.checkpoint import load_checkpoint
        loaded = load_checkpoint(path)
        if loaded.eval_summary.get("output_semantics", "policy_logits") != "policy_logits":
            raise ValueError(f"{name} does not output policy logits")
        self.name, self.network, self.torch = name, loaded.network.eval(), torch

    def ranks(self, states, chosen, engine):
        """Rank (1 = top) of each chosen action id among legal actions, its probability and the top-3 ids."""
        from agent_system.training.dqn.policy_research import mask, observation
        from agent_system.training.dqn.observation_cnn import CNN_V2_CHANNELS, distance_planes
        torch = self.torch
        out = []
        for start in range(0, len(states), 512):
            batch = states[start:start + 512]
            obs = np.stack([observation(s) for s in batch])
            if self.network.in_channels == CNN_V2_CHANNELS:
                # dqn_obs_cnn_v2 also reads the engine distance planes.
                obs = np.concatenate((obs, np.stack([distance_planes(s) for s in batch])), axis=1)
            obs = torch.from_numpy(obs)
            legal = torch.from_numpy(np.stack([mask(engine, s) for s in batch]))
            with torch.no_grad():
                logp = self.network(obs).masked_fill(~legal, -torch.inf).log_softmax(-1)
            order = logp.argsort(-1, descending=True)
            for i, action_id in enumerate(chosen[start:start + 512]):
                position = int((order[i] == action_id).nonzero()[0, 0]) + 1
                out.append((position, float(logp[i, action_id].exp()), order[i, :3].tolist()))
        return out


def _wire(action_id, state):
    from agent_system.analysis.state import wire_action
    from agent_system.training.dqn.action_space import decode_action_id
    return wire_action(decode_action_id(action_id, state.current_player))


def _reference_agent(spec):
    from agent_system.definition.agent_spec import parse_agent_spec
    from agent_system.evaluation.arena.agents.core import AgentInstance
    from agent_system.evaluation.arena.agents.loader import materialize_agent
    if not spec.get("deterministic", False):
        raise ValueError("The reference opponent must be deterministic so its choices can be recomputed")
    return AgentInstance(materialize_agent(parse_agent_spec(spec)), 0)


def diagnose(runs, agents, reference="minimax_d2", models=None, max_choice_positions=4000, max_examples=24,
             progress=print):
    """Diagnosis report (JSON-ready) over the games between ``agents`` and ``reference`` in the gate ``runs``."""
    from agent_system.analysis.state import to_position
    from agent_system.games.quoridor import Quoridor
    from backend.adapters.engine_adapter import _action_to_engine
    from agent_system.training.dqn.action_space import encode_engine_action
    quoridor = Quoridor()
    engine = quoridor.engine
    sources, reference_spec = [], None
    usage = defaultdict(lambda: {"games": 0, "decisive": 0, "wins": 0, "actions": 0, "walls": 0,
                                 "phase": Counter(), "phase_walls": Counter(), "gains": [],
                                 "walls_left_losses": [], "walls_left_wins": []})
    reference_positions = []   # (agent faced, ply, state, action, gain)
    candidate_positions = []   # (agent, ply, state, action, lost)
    seen = set()
    for run in runs:
        manifest, book, blocks = load_gate(run)
        specs = {a["id"]: a for a in manifest["roster"]["agents"]}
        if reference not in specs:
            raise ValueError(f"{run} has no {reference}")
        reference_spec = reference_spec or specs[reference]
        if specs[reference] != reference_spec:
            raise ValueError("The reference opponent differs between gate runs")
        present = [a for a in agents if a in specs]
        sources.append({"run": Path(run).name, "manifest_sha256": manifest.get("manifest_sha256"),
                        "agents": present})
        for block in blocks:
            pair = {block["a"], block["b"]}
            if reference not in pair or not pair & set(present) or block["control"]:
                continue
            agent = (pair - {reference}).pop()
            for game in block["games"]:
                seats = {1: game["p1"], 2: game["p2"]}
                for side in (agent, reference):
                    key = (agent, side)
                    row = usage[key]
                    row["games"] += 1
                    if game["winner"] is not None:
                        row["decisive"] += 1
                        row["wins"] += game["winner"] == side
                final = None
                for ply, seat, state, action in replay(game, book[block["opening_id"]], quoridor):
                    side = seats[seat]
                    row = usage[(agent, side)]
                    row["actions"] += 1
                    row["phase"][phase(ply)] += 1
                    before = path_lengths(state, engine)
                    after_state = quoridor.apply(state, encode_engine_action(_action_to_engine(action)))
                    gain = None
                    if kind(action) == "wall":
                        row["walls"] += 1
                        row["phase_walls"][phase(ply)] += 1
                        gain = wall_gain(before, path_lengths(after_state, engine), seat)
                        row["gains"].append(gain)
                    final = after_state
                    # Deterministic cycles repeat positions; each distinct position counts once per side.
                    digest = hashlib.sha256(json.dumps([side, quoridor.serialize(state)], sort_keys=True).encode()).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    if side == reference:
                        reference_positions.append((agent, ply, state, action, gain))
                    else:
                        candidate_positions.append((agent, ply, state, action, game["winner"] == reference))
                if game["winner"] is not None and final is not None:
                    from quoridor_engine import Player
                    for side in (agent, reference):
                        seat = 1 if seats[1] == side else 2
                        left = final.walls_remaining(Player.P1 if seat == 1 else Player.P2)
                        usage[(agent, side)]["walls_left_wins" if game["winner"] == side else "walls_left_losses"].append(left)
        progress(f"{Path(run).name}: {len(reference_positions)} reference and {len(candidate_positions)} candidate positions")

    wall_usage = []
    for (agent, side), row in sorted(usage.items()):
        gains = row["gains"]
        wall_usage.append({
            "agent": agent, "side": side, "is_reference": side == reference, "games": row["games"],
            "decisive": row["decisive"], "decisive_win_rate": _rate(row["wins"], row["decisive"]),
            "actions": row["actions"], "wall_rate": _rate(row["walls"], row["actions"]),
            "by_phase": [{"phase": label, "actions": row["phase"][label],
                          "wall_rate": _rate(row["phase_walls"][label], row["phase"][label])} for *_, label in PHASES],
            "wall_gain": {"walls": len(gains), "mean": float(np.mean(gains)) if gains else None,
                          "share_ge2": _rate(sum(g >= 2 for g in gains), len(gains)),
                          "share_le0": _rate(sum(g <= 0 for g in gains), len(gains))},
            "walls_left_when_losing": float(np.mean(row["walls_left_losses"])) if row["walls_left_losses"] else None,
            "walls_left_when_winning": float(np.mean(row["walls_left_wins"])) if row["walls_left_wins"] else None})

    prior = []
    examples = []
    loaded = [PriorModel(name, path) for name, path in (models or {}).items()]
    states = [p[2] for p in reference_positions]
    chosen = [encode_engine_action(_action_to_engine(p[3])) for p in reference_positions]
    for model in loaded:
        ranks = model.ranks(states, chosen, engine)
        groups = defaultdict(list)
        for (agent, ply, state, action, gain), (rank, prob, top) in zip(reference_positions, ranks):
            for key in (("all",), ("phase", phase(ply)), ("kind", kind(action))):
                groups[key].append((rank, prob))
            if kind(action) == "wall" and gain is not None and gain >= 2:
                groups[("kind", "wall_gain_ge2")].append((rank, prob))
                if rank > 10:
                    examples.append({"model": model.name, "faced": agent, "ply": ply, "gain": gain, "rank": rank,
                                     "probability": prob, "reference_action": action,
                                     "model_top": [_wire(int(a), state) for a in top], "position": to_position(state)})

        def summary(rows):
            r = [x for x, _ in rows]
            return {"positions": len(rows), "top1": _rate(sum(x == 1 for x in r), len(r)),
                    "top3": _rate(sum(x <= 3 for x in r), len(r)), "median_rank": _median(r),
                    "mean_probability": float(np.mean([p for _, p in rows])) if rows else None,
                    "rank_histogram": {label: sum(rank_bucket(x) == label for x in r) for *_, label in RANKS}}
        prior.append({"model": model.name, **summary(groups[("all",)]),
                      "by_phase": [{"phase": label, **summary(groups[("phase", label)])} for *_, label in PHASES],
                      "by_kind": [{"kind": k, **summary(groups[("kind", k)])} for k in ("pawn", "wall", "wall_gain_ge2")]})
        progress(f"prior {model.name}: {len(ranks)} positions")
    examples.sort(key=lambda e: (-e["gain"], -e["rank"]))

    choices = []
    referee = _reference_agent(reference_spec)
    by_agent = defaultdict(list)
    for item in candidate_positions:
        by_agent[item[0]].append(item)
    for agent, items in sorted(by_agent.items()):
        # A deterministic evenly spaced subsample keeps the recomputation bounded.
        step = max(1, len(items) // max_choice_positions)
        confusion = Counter()
        agree = Counter()
        totals = Counter()
        gains = defaultdict(list)
        for _, ply, state, action, lost in items[::step]:
            suggested = referee.act(quoridor.serialize(state))
            outcome = "lost" if lost else "other"
            confusion[(kind(suggested), kind(action))] += 1
            same = (suggested["type"], tuple(suggested["target"])) == (action["type"], tuple(action["target"]))
            agree[outcome] += same
            totals[outcome] += 1
            if kind(suggested) == "wall":
                before = path_lengths(state, engine)
                seat = suggested["player"]
                after = quoridor.apply(state, encode_engine_action(_action_to_engine(suggested)))
                gains["reference_wall"].append(wall_gain(before, path_lengths(after, engine), seat))
        positions = sum(totals.values())
        choices.append({"agent": agent, "positions": positions, "sampled_every": step,
                        "agreement": _rate(sum(agree.values()), positions),
                        "agreement_in_lost_games": _rate(agree["lost"], totals["lost"]),
                        "agreement_in_other_games": _rate(agree["other"], totals["other"]),
                        "confusion": {f"{r}->{c}": confusion[(r, c)] for r in ("pawn", "wall") for c in ("pawn", "wall")},
                        "reference_wall_gain_mean": float(np.mean(gains["reference_wall"])) if gains["reference_wall"] else None})
        progress(f"choices {agent}: {positions} positions")

    return {"version": 1, "reference": reference, "reference_spec": reference_spec, "agents": agents,
            "models": {m.name: str(p) for m, p in zip(loaded, (models or {}).values())}, "sources": sources,
            "phases": [label for *_, label in PHASES], "rank_buckets": [label for *_, label in RANKS],
            "positions": {"reference": len(reference_positions), "candidate": len(candidate_positions)},
            "wall_usage": wall_usage, "prior": prior, "choices": choices, "examples": examples[:max_examples]}
