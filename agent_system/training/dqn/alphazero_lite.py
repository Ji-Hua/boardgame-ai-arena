"""Outcome calibration and small-scale MCTS policy/value learning.

No teacher labels, reward shaping or evaluation games enter the replay. Recorded Arena games may supply
starting positions only (``start_positions``, mined by ``start_positions.py`` with the protected gate openings
left out); every move and target from there on comes from this run's own play. The
value head is frozen-policy calibrated before ANY MCTS is used. Draw targets
are explicit experimental adjudications (threefold repetition / ply limit).
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import copy
import gzip
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from quoridor_engine import Player, RuleEngine

from agent_system.analysis.state import to_position, wire_action
from agent_system.runtime.search import gumbel as python_gumbel, puct as python_puct, rust as rust_search
from agent_system.runtime.search.gumbel import GumbelConfig
from agent_system.runtime.search.puct import SearchConfig, TorchEvaluator, path_features
from .action_space import decode_action_id, encode_engine_action
from .behaviour import window_rates
from .checkpoint import load_checkpoint, save_checkpoint
from .demonstrations import symmetry_key
from .distillation import reflect_batch, reflection_permutation
from .model import CNNQNetwork, normalize_value_arch, value_output_layer
from .observation_cnn import CNN_CHANNELS, CNN_V2_CHANNELS, distance_planes
from .opponent import GreedyOpponent
from .policy_research import ComputeMeter, observation, mask, write_json
from .start_positions import load_start_positions, start_state


def actor_hash(network):
    return hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes()
        for name, t in network.state_dict().items() if not name.startswith("value_head."))).hexdigest()


def prefix_action(engine, state, rng):
    """Sample with .7 pawn probability over nonterminal prefix actions.

    A random opening is a starting position, not a completed training game.
    Quoridor walls cannot end a game; a winning pawn destination can be filtered
    without repeatedly sampling or inventing a terminal state to train on.
    """
    goal = 8 if state.current_player == Player.P1 else 0
    actions = [a for a in engine.legal_actions(state) if not (a.kind == "MovePawn" and a.target_y == goal)]
    pawns = [a for a in actions if a.kind == "MovePawn"]
    walls = [a for a in actions if a.kind != "MovePawn"]
    if not actions:
        return None
    return rng.choice(pawns if pawns and (not walls or rng.random() < .7) else walls)


def initialize(parent_path, parent_sha256, value_arch=None, reset_value=False):
    """The parent network; with ``reset_value`` its actor under a fresh ``value_arch`` value head."""
    if hashlib.sha256(Path(parent_path).read_bytes()).hexdigest() != parent_sha256:
        raise ValueError("Parent checkpoint checksum mismatch")
    parent = load_checkpoint(parent_path).network
    if not isinstance(parent, CNNQNetwork) or parent.hierarchical:
        raise ValueError("AlphaZero-lite requires the existing flat CNN policy")
    if reset_value:
        if value_arch is None:
            raise ValueError("value_reset needs value_arch, the architecture of the new value head")
        state = {k: v for k, v in parent.state_dict().items() if not k.startswith("value_head.")}
        parent = CNNQNetwork(in_channels=parent.in_channels, cnn_channels=parent.cnn_channels,
            action_count=parent.action_count, dense_width=parent.dense_width, activation=parent.activation,
            variant=parent.variant)
        parent.load_state_dict(state)
    if parent.value_head is not None:
        if value_arch is not None and normalize_value_arch(value_arch) != parent.value_arch:
            raise ValueError("value_arch differs from the parent's value head; calibrate from an actor-only checkpoint")
        return parent
    network = CNNQNetwork(in_channels=parent.in_channels, cnn_channels=parent.cnn_channels,
        action_count=parent.action_count, dense_width=parent.dense_width,
        activation=parent.activation, variant=parent.variant, value_head=True, value_arch=value_arch)
    missing, unexpected = network.load_state_dict(parent.state_dict(), strict=False)
    if not missing or any(not k.startswith("value_head.") for k in missing) or unexpected:
        raise ValueError("Unexpected parent parameter mismatch")
    assert actor_hash(network) == actor_hash(parent)
    return network.eval()  # BatchNorm (tower) must use its stored statistics


STUDENT_INPUTS = {"board": CNN_CHANNELS, "distance": CNN_V2_CHANNELS}


def widen_input(network, channels):
    """Copy of ``network`` that reads ``channels`` input planes. Weights on the added planes start
    at zero, so the copy computes exactly what the original does until it trains."""
    if network.in_channels == channels:
        return copy.deepcopy(network)
    if network.in_channels > channels:
        raise ValueError(f"Cannot narrow a {network.in_channels}-plane network to {channels} planes")
    wide = CNNQNetwork(in_channels=channels, cnn_channels=network.cnn_channels, action_count=network.action_count,
        dense_width=network.dense_width, activation=network.activation, hierarchical=network.hierarchical,
        value_head=network.value_head is not None, variant=network.variant, value_arch=network.value_arch)
    state = wide.state_dict()
    for key, value in network.state_dict().items():
        if state[key].shape != value.shape:
            # Only layers that read the input planes differ, and only along the input axis.
            if value.dim() != 4 or state[key].shape[1] != channels or state[key].shape[:1] + state[key].shape[2:] != value.shape[:1] + value.shape[2:]:
                raise ValueError(f"Unexpected shape change in {key}")
            padded = torch.zeros_like(state[key])
            padded[:, :value.shape[1]] = value
            value = padded
        state[key] = value
    wide.load_state_dict(state)
    return wide.eval().to(next(network.parameters()).device)


# alphazero.search_backend: where the PUCT and Gumbel trees live. "rust" (quoridor_engine.SearchBatch) gives the
# same PUCT results bit for bit and Gumbel up to exp/log rounding; the network stays in PyTorch either way.
SEARCH_BACKENDS = {
    "python": (python_puct.search_batch, python_gumbel.gumbel_search_batch),
    "rust": (rust_search.search_batch, rust_search.gumbel_search_batch),
}


def search_backend(config):
    backend = config.get("search_backend", "python")
    if backend not in SEARCH_BACKENDS:
        raise ValueError(f"search_backend must be one of {sorted(SEARCH_BACKENDS)}")
    return backend


STUDENT_TARGETS = ("puct", "gumbel")  # PUCT root visit distribution, or Gumbel's improved policy


def student_data(data, channels, target="puct"):
    """Rows as the student sees them: v1 planes, plus the stored distance planes for v2 inputs, and ``pi`` the
    chosen search target (``pi_gumbel`` holds Gumbel's improved policy when the teacher ran both searches)."""
    if target not in STUDENT_TARGETS:
        raise ValueError(f"Unknown student target {target!r}; known: {STUDENT_TARGETS}")
    if target == "gumbel":
        if "pi_gumbel" not in data:
            raise ValueError("Gumbel targets need a teacher that also ran Gumbel search (alphazero.targets)")
        data = {**data, "pi": data["pi_gumbel"]}
    if channels == CNN_CHANNELS:
        return data
    return {**data, "obs": torch.cat((data["obs"], data["distance"]), 1)}


def target_settings(config):
    """Dual-target teacher (distillation only): every position is searched by PUCT and by Gumbel AlphaZero with the
    same evaluator and simulation budget, so students differ only in their target. ``behavior`` says whose move is
    played: alternate (even episodes PUCT, odd Gumbel), puct or gumbel. None when the teacher runs PUCT only."""
    targets = config.get("targets")
    if targets is None:
        return None
    if config.get("phase") != "distillation":
        raise ValueError("Dual search targets are for distillation only")
    if set(targets) - {"behavior", "gumbel"} or targets.get("behavior", "alternate") not in ("alternate", "puct", "gumbel"):
        raise ValueError("targets takes behavior (alternate, puct or gumbel) and gumbel settings")
    gumbel = GumbelConfig(simulations=config["search"]["simulations"], max_depth=config["search"].get("max_depth", 128),
                          **targets.get("gumbel", {}))
    return targets.get("behavior", "alternate"), gumbel


def reflect_examples(obs, legal, pi, flip_x, flip_y):
    dummy = torch.zeros(len(obs), dtype=torch.long, device=obs.device)
    obs, legal, _ = reflect_batch(obs, legal, dummy, flip_x, flip_y)
    return obs, legal, pi[:, reflection_permutation(flip_x, flip_y, obs.device)]


def check_targets(legal, pi):
    if not bool(legal.any(-1).all()) or not bool(torch.isfinite(pi).all()) or bool((pi < 0).any()):
        raise ValueError("Invalid legal mask or visit targets")
    if bool((pi.masked_select(~legal) != 0).any()) or not torch.allclose(pi.sum(-1), torch.ones(len(pi), device=pi.device), atol=1e-5):
        raise ValueError("Visit targets must normalize over legal actions only")


def policy_loss(logits, legal, pi):
    """Masked soft cross-entropy against visit distributions."""
    check_targets(legal, pi)
    # Avoid 0 * -inf when illegal targets are zero.
    logp = logits.masked_fill(~legal, -torch.inf).log_softmax(-1).masked_fill(~legal, 0.)
    return -(pi * logp).sum(-1).mean()


def policy_value_loss(logits, values, legal, pi, outcomes, value_weight=1.):
    policy = policy_loss(logits, legal, pi)
    value = (values - outcomes).square().mean()
    return policy + value_weight * value, policy, value


STUDENT_KEYS = {"name", "lr", "epochs", "input", "target", "grad_clip_norm",
                "target_temperature", "top1_weight", "changed_weight", "select"}
STUDENT_SELECT = ("cross_entropy", "top1", "sym_top1")


def check_student(student):
    """Distillation options. ``target_temperature`` (tau, default 1) trains on the target raised to 1/tau and
    renormalised (tau < 1 sharpens it); ``top1_weight`` adds that multiple of the cross-entropy with the target's
    first choice; ``changed_weight`` gives positions where the search's first choice differs from the parent
    network's own 1 + that weight; ``select`` keeps the epoch with the lowest held-out cross-entropy (default), the
    highest held-out top-1 agreement (top1) or the highest reflection-averaged top-1 agreement (sym_top1, see
    ``symmetric_agreement``)."""
    unknown = set(student) - STUDENT_KEYS
    if unknown:
        raise ValueError(f"Unknown student settings {sorted(unknown)}")
    tau = student.get("target_temperature", 1.)
    if isinstance(tau, bool) or not 0 < float(tau) <= 1:
        raise ValueError("target_temperature must be in (0, 1]")
    for key in ("top1_weight", "changed_weight"):
        value = student.get(key, 0.)
        if isinstance(value, bool) or not 0 <= float(value) <= 100:
            raise ValueError(f"{key} must be in [0, 100]")
    if student.get("select", "cross_entropy") not in STUDENT_SELECT:
        raise ValueError(f"select must be one of {STUDENT_SELECT}")


def sharpen(pi, temperature):
    if temperature == 1:
        return pi
    sharp = pi.pow(1. / temperature)
    return sharp / sharp.sum(-1, keepdim=True)


def student_loss(logits, legal, pi, changed, student):
    """Per-row weighted distillation loss; with the default settings it equals ``policy_loss``."""
    check_targets(legal, pi)
    logp = logits.masked_fill(~legal, -torch.inf).log_softmax(-1).masked_fill(~legal, 0.)
    target = sharpen(pi, float(student.get("target_temperature", 1.)))
    loss = -(target * logp).sum(-1)
    if student.get("top1_weight", 0.):
        loss = loss - float(student["top1_weight"]) * logp.gather(-1, pi.argmax(-1, keepdim=True)).squeeze(-1)
    if student.get("changed_weight", 0.):
        weight = 1. + float(student["changed_weight"]) * changed.float()
        return (loss * weight).sum() / weight.sum()
    return loss.mean()


def value_head_hash(network):
    return hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes()
        for name, t in network.state_dict().items() if name.startswith("value_head."))).hexdigest()


REFLECTIONS = ((False, False), (True, False), (False, True), (True, True))


def symmetric_agreement(network, data, ids, device):
    """Top-1 agreement averaged over the four board reflections. The search's targets lean on the network that
    produced them (its prior), so a teacher network agrees with its own search more in the orientation it was
    searched in than in the reflected ones (round 4: 0.90 against 0.81). The reflected average removes that
    advantage and compares parent and students fairly."""
    hits, walls, wall_hits = 0, 0, 0
    with torch.no_grad():
        for flip_x, flip_y in REFLECTIONS:
            for offset in range(0, len(ids), 2048):
                rows = ids[offset:offset + 2048]
                x, legal, pi = [data[k][rows].to(device) for k in ("obs", "legal", "pi")]
                x, legal, pi = reflect_examples(x, legal, pi, flip_x, flip_y)
                student = network(x).masked_fill(~legal, -torch.inf).argmax(-1)
                teacher = pi.argmax(-1)
                wall = teacher >= 81
                hits += int((student == teacher).sum())
                walls += int(wall.sum())
                wall_hits += int((student == teacher)[wall].sum())
    return {"sym_top1_agreement": hits / (len(REFLECTIONS) * len(ids)),
            "sym_wall_top1_agreement": wall_hits / walls if walls else None}


def policy_metrics(network, data, ids, device):
    """Held-out agreement of the network's policy logits with the search visit distributions."""
    sums, walls = Counter(), Counter()
    with torch.no_grad():
        for offset in range(0, len(ids), 2048):
            rows = ids[offset:offset + 2048]
            x, legal, pi = [data[k][rows].to(device) for k in ("obs", "legal", "pi")]
            logp = network(x).masked_fill(~legal, -torch.inf).log_softmax(-1)
            student, teacher = logp.argmax(-1), pi.argmax(-1)
            # Rank of the teacher's first choice among the student's top five (illegal moves rank last).
            hit = logp.topk(min(5, logp.shape[-1]), -1).indices == teacher[:, None]
            sums["cross_entropy"] += float(-(pi * logp.masked_fill(~legal, 0.)).sum())
            sums["teacher_entropy"] += float(-(pi * pi.clamp_min(1e-12).log()).sum())
            sums["top1_agreement"] += int((student == teacher).sum())
            sums["top3_agreement"] += int(hit[:, :3].any(-1).sum())
            sums["top5_agreement"] += int(hit.any(-1).sum())
            # Action ids >= 81 are walls in the flat action space.
            sums["student_wall_rate"] += int((student >= 81).sum())
            sums["teacher_wall_rate"] += int((teacher >= 81).sum())
            wall = teacher >= 81
            walls["top1"] += int((student == teacher)[wall].sum())
            walls["top5"] += int(hit.any(-1)[wall].sum())
    metrics = {k: v / len(ids) for k, v in sums.items()}
    metrics["kl"] = metrics["cross_entropy"] - metrics["teacher_entropy"]
    metrics.update(symmetric_agreement(network, data, ids, device))
    teacher_walls = sums["teacher_wall_rate"]
    # On positions where the teacher's search chose a wall: does the student rank that wall first / in its top 5?
    metrics["teacher_wall_positions"] = teacher_walls
    metrics["wall_top1_agreement"] = walls["top1"] / teacher_walls if teacher_walls else None
    metrics["wall_top5_agreement"] = walls["top5"] / teacher_walls if teacher_walls else None
    return metrics


def distill(network, data, student, batch_size, weight_decay, device, meter, rng):
    """Train the actor on search visit distributions with the value head frozen.

    Validation games (``episode % 5 == 0``) are wholly withheld; the epoch with the lowest
    held-out cross-entropy (or, with ``select: top1``, the highest held-out top-1 agreement) is kept,
    and epoch 0 (the parent policy) is a valid choice. See ``check_student`` for the loss settings.
    """
    check_student(student)
    validation = data["episode"] % 5 == 0
    if not bool(validation.any()) or not bool((~validation).any()):
        raise ValueError("Policy distillation needs both training and validation games")
    value_before = value_head_hash(network)
    actor = [p for name, p in network.named_parameters() if not name.startswith("value_head.")]
    for p in network.parameters():
        p.requires_grad_(False)
    for p in actor:
        p.requires_grad_(True)
    train_ids, val_ids = torch.where(~validation)[0], torch.where(validation)[0]
    # A fixed sample of training rows, as large as the validation set: fit (train) against generalisation (held out).
    probe = train_ids[torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(0))[:len(val_ids)]]
    # Positions where the search changed the parent network's first choice (reflection keeps this flag).
    with torch.no_grad():
        changed = torch.cat([network(data["obs"][offset:offset + 4096].to(device)).masked_fill(
            ~data["legal"][offset:offset + 4096].to(device), -torch.inf).argmax(-1).cpu()
            != data["pi"][offset:offset + 4096].argmax(-1) for offset in range(0, len(data["obs"]), 4096)])
    optimizer = torch.optim.AdamW(actor, lr=student["lr"], weight_decay=weight_decay)
    select = student.get("select", "cross_entropy")

    def score(metrics):
        return metrics["cross_entropy"] if select == "cross_entropy" else -metrics[f"{select}_agreement"]

    def measured(epoch, **extra):
        fit = policy_metrics(network, data, probe, device)
        return {"epoch": epoch, **extra, **policy_metrics(network, data, val_ids, device),
                "train_top1_agreement": fit["top1_agreement"], "train_wall_top1_agreement": fit["wall_top1_agreement"],
                "train_sym_top1_agreement": fit["sym_top1_agreement"]}

    history = [measured(0)]
    best, selected_epoch = score(history[0]), 0
    best_state = copy.deepcopy(network.state_dict())
    updates = 0
    for epoch in range(1, student["epochs"] + 1):
        order = train_ids[torch.randperm(len(train_ids))]
        loss_sum = 0.
        with meter.measure("distillation_update_seconds"):
            for offset in range(0, len(order), batch_size):
                ids = order[offset:offset + batch_size]
                x, legal, pi = [data[k][ids].to(device) for k in ("obs", "legal", "pi")]
                # Only the policy trains, so every board reflection is available.
                x, legal, pi = reflect_examples(x, legal, pi, rng.random() < .5, rng.random() < .5)
                loss = student_loss(network(x), legal, pi, changed[ids].to(device), student)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor, student.get("grad_clip_norm", 1.))
                optimizer.step()
                loss_sum += float(loss.detach()) * len(ids)
                updates += 1
        history.append(measured(epoch, train_loss=loss_sum / len(order)))
        print(json.dumps({"student": student["name"], **history[-1]}), flush=True)
        if score(history[-1]) < best:
            best, selected_epoch = score(history[-1]), epoch
            best_state = copy.deepcopy(network.state_dict())
    network.load_state_dict(best_state)
    for p in network.parameters():
        p.requires_grad_(True)
    assert value_head_hash(network) == value_before, "Distillation modified the value head"
    return {"student": student, "selected_epoch": selected_epoch, "heldout": history[selected_epoch],
        "parent_heldout": history[0], "train_examples": len(train_ids), "validation_examples": len(val_ids),
        "train_games": len(data["episode"][~validation].unique()),
        "validation_games": len(data["episode"][validation].unique()),
        "changed_positions": int(changed.sum()), "positions": len(changed),
        "gradient_updates": updates, "value_head_sha256": value_before, "history": history}


def collect(network, config, first, count, device, meter, *, calibration=False, starts=None, search=None):
    """Batched independent games; each recorded row has its own current player.

    With ``starts`` (mined start positions, see ``start_positions``), a game begins from one of them with
    probability ``config["start_positions"]["fraction"]`` instead of a random prefix; the choice has its own
    random stream, so games that keep a random prefix are unchanged. ``search`` overrides ``calibration`` for
    the moves: a calibration game played by PUCT search (``calibration_search``) still records no Gumbel target."""
    search = not calibration if search is None else search
    engine, greedy = RuleEngine.standard(), GreedyOpponent()
    games, keys, totals = [], set(), Counter()
    evaluator = TorchEvaluator(network, device, meter)
    search_config = SearchConfig(**config["search"])
    search_batch, gumbel_search_batch = SEARCH_BACKENDS[search_backend(config)]
    dual = None if calibration else target_settings(config)
    fraction = config["start_positions"]["fraction"] if starts else 0.
    for index in range(first, first + count):
        seed = config["rollout_seed"] + index * 104729
        rng, nrng = random.Random(seed), np.random.default_rng(seed)
        state, prefix, start = engine.initial_state(), [], None
        srng = random.Random(f"start-{seed}")
        if fraction and srng.random() < fraction:
            start = srng.randrange(len(starts))
            state = start_state(starts[start])
            totals["mined_starts"] += 1
        for _ in range(0 if start is not None else rng.randrange(config["random_prefix_max"] + 1)):
            keys.add(symmetry_key(observation(state)))
            action = prefix_action(engine, state, rng)
            if action is None:
                break
            prefix.append(wire_action(action))
            state = engine.apply_action(state, action)
            if engine.is_game_over(state):
                raise ValueError("Random prefix reached a terminal state")
        totals["prefix_plies"] += len(prefix)
        games.append({"state": state, "episode": index + 1, "rng": rng, "nrng": nrng,
            # Gumbel noise has its own stream, so adding Gumbel targets leaves the PUCT games' sampling unchanged.
            "grng": np.random.default_rng([seed, 1]),
            "actor": "puct" if dual is None or dual[0] == "puct" or (dual[0] == "alternate" and index % 2 == 0) else "gumbel",
            "prefix": prefix, "start": start, "opening": to_position(state), "rows": [], "actions": [],
            "seen": Counter({observation(state).tobytes(): 1}), "done": False,
            # By default half the calibration games face Greedy; calibration_greedy false keeps them all self-play.
            "greedy_seat": (Player.P1 if index // 2 % 2 == 0 else Player.P2)
                if calibration and not search and config.get("calibration_greedy", True) and index % 2 == 0 else None})
    while active := [g for g in games if not g["done"]]:
        obs = np.stack([observation(g["state"]) for g in active])
        legal = np.stack([mask(engine, g["state"]) for g in active])
        if not search:
            planes = obs if network.in_channels == CNN_CHANNELS else np.concatenate(
                (obs, np.stack([distance_planes(g["state"], engine.topology) for g in active])), 1)
            with torch.inference_mode(), meter.measure("calibration_rollout_seconds"):
                logits = network(torch.from_numpy(planes).to(device))
                lm = torch.from_numpy(legal).to(device)
                probabilities = (logits / config.get("calibration_temperature", .8)).masked_fill(~lm, -torch.inf).softmax(-1).cpu().numpy()
            totals.update(model_evaluations=len(active), forward_batches=1)
            results = None
        else:
            results = search_batch([g["state"] for g in active], evaluator, search_config,
                                   rngs=[g["nrng"] for g in active], engine=engine)
            gumbels = None if dual is None else gumbel_search_batch(
                [g["state"] for g in active], evaluator, dual[1], rngs=[g["grng"] for g in active], engine=engine)
        for i, game in enumerate(active):
            state = game["state"]
            keys.add(symmetry_key(obs[i]))
            # ``seen`` already counts the current position once; a second count means it occurred earlier.
            totals["repeated_positions"] += game["seen"][obs[i].tobytes()] >= 2
            if not search:
                pi = probabilities[i].astype(np.float64)
                pi /= pi.sum()
                chosen = int(game["nrng"].choice(len(pi), p=pi))
                if game["greedy_seat"] == state.current_player:
                    chosen = greedy.select_action_id(engine, state, np.flatnonzero(legal[i]).tolist(), game["rng"])
            else:
                result = results[i]
                pi = result.distribution
                # The acting search plays: its own target is the sampling distribution in the opening plies.
                acting = result if game["actor"] == "puct" else gumbels[i]
                if len(game["actions"]) < config["temperature_plies"]:
                    sampling = (pi if game["actor"] == "puct" else acting.policy).astype(np.float64)
                    chosen = int(game["nrng"].choice(len(sampling), p=sampling / sampling.sum()))
                else:
                    chosen = acting.action_id
                if gumbels is not None:
                    for key, value in gumbels[i].stats.items():
                        if key not in ("max_depth", "model_evaluations"):
                            totals[f"gumbel_{key}"] += value
                    totals["gumbel_actor_plies"] += game["actor"] == "gumbel"
                    totals["targets_same_argmax"] += int(np.argmax(pi)) == int(np.argmax(gumbels[i].policy))
                for key, value in result.stats.items():
                    if key == "max_depth":
                        totals["max_search_depth"] = max(totals["max_search_depth"], value)
                    elif key != "model_evaluations":
                        totals[key] += value
            totals["wall_actions"] += chosen >= 81
            row = {"obs": obs[i], "legal": legal[i], "pi": pi.astype(np.float32),
                   "path": path_features(state, engine.topology),
                   "distance": distance_planes(state, engine.topology),
                   "player": state.current_player, "episode": game["episode"]}
            if not calibration and dual is not None:
                row["pi_gumbel"] = gumbels[i].policy.astype(np.float32)
            game["rows"].append(row)
            action = decode_action_id(chosen, state.current_player)
            game["actions"].append(wire_action(action))
            state = game["state"] = engine.apply_action(state, action)
            totals["env_plies"] += 1
            key = observation(state).tobytes()
            game["seen"][key] += 1
            terminal = engine.is_game_over(state)
            repeated = game["seen"][key] >= 3
            capped = len(game["actions"]) >= config["max_plies"]
            if terminal or repeated or capped:
                winner = engine.winner(state) if terminal else None
                game["done"] = True
                game["termination"] = "goal" if terminal else "threefold_repetition" if repeated else "ply_limit"
                game["winner"] = (1 if winner == Player.P1 else 2) if terminal else None
                for row in game["rows"]:
                    row["outcome"] = (1. if row["player"] == winner else -1.) if terminal else 0.
                totals[game["termination"]] += 1
    rows, traces = [], []
    for game in games:
        rows.extend(game["rows"])
        traces.append({k: game[k] for k in ("episode", "prefix", "start", "opening", "actions", "termination", "winner")})
    totals.update(evaluator.stats)
    totals["games"] += len(games)
    totals["training_examples"] += len(rows)
    return rows, totals, traces, keys


# alphazero.selfplay_workers > 1: collection batches are played in that many spawned processes, each with one torch
# thread, while the network is fixed (calibration and distillation). Every game's random streams depend on its
# episode number only and a batch is always played whole, so the games equal those of one process on the same device.
MAX_SELFPLAY_WORKERS = 12
_WORKER = None


def selfplay_workers(config, fixed_network):
    workers = config.get("selfplay_workers", 1)
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= MAX_SELFPLAY_WORKERS:
        raise ValueError(f"selfplay_workers must be an integer in [1, {MAX_SELFPLAY_WORKERS}]")
    if workers > 1 and not fixed_network:
        raise ValueError("Parallel self-play needs a fixed network (calibration or distillation phase)")
    device = config.get("selfplay_device")
    if device is not None and (workers == 1 or device not in ("cpu", "cuda")):
        raise ValueError("selfplay_device (cpu or cuda) applies to parallel self-play (selfplay_workers > 1) only")
    return workers


def _worker_init(network, config, device, starts, calibration, search):
    global _WORKER
    torch.set_num_threads(1)
    _WORKER = (network.to(device).eval(), config, device, starts, calibration, search)


def _worker_collect(task):
    network, config, device, starts, calibration, search = _WORKER
    meter = ComputeMeter(device)
    rows, totals, traces, keys = collect(network, config, *task, device, meter, calibration=calibration,
                                         starts=starts, search=search)
    return row_tensors(rows), totals, traces, keys, dict(meter.seconds)


def collected(network, config, tasks, device, meter, *, calibration, starts, search):
    """``collect`` results for each (first, count) batch, in order, with the rows as ``row_tensors``."""
    workers = selfplay_workers(config, True)
    if workers == 1:
        for first, count in tasks:
            rows, totals, traces, keys = collect(network, config, first, count, device, meter, calibration=calibration,
                                                 starts=starts, search=search)
            yield row_tensors(rows), totals, traces, keys
        return
    context = torch.multiprocessing.get_context("spawn")
    snapshot = copy.deepcopy(network).cpu()
    with context.Pool(workers, initializer=_worker_init, initargs=(snapshot, config, config.get("selfplay_device", device),
                                                                   starts, calibration, search)) as pool:
        for batch, totals, traces, keys, seconds in pool.imap(_worker_collect, tasks):
            meter.seconds.update(seconds)
            yield batch, totals, traces, keys


def row_tensors(rows):
    keys = (("obs", np.float32), ("legal", np.bool_), ("pi", np.float32), ("path", np.float32),
            ("distance", np.float32), ("outcome", np.float32), ("episode", np.int64))
    if rows and "pi_gumbel" in rows[0]:
        keys += (("pi_gumbel", np.float32),)
    return {key: torch.from_numpy(np.asarray([r[key] for r in rows], dtype=dtype)) for key, dtype in keys}


def value_metrics(pred, target, train_mean):
    return {"mse": float((pred - target).square().mean()), "zero_mse": float(target.square().mean()),
            "train_mean_mse": float((target - train_mean).square().mean()),
            "prediction_mean": float(pred.mean()), "target_mean": float(target.mean()),
            "sign_accuracy_nondraw": float(((pred[target != 0] > 0) == (target[target != 0] > 0)).float().mean()) if bool((target != 0).any()) else None}


def calibrate(network, data, config, device, meter):
    # Validation games are wholly withheld, not a random split of nearby states.
    validation = data["episode"] % 5 == 0
    if not bool(validation.any()) or not bool((~validation).any()):
        raise ValueError("Value calibration needs both training and validation games")
    before = actor_hash(network)
    for p in network.parameters():
        p.requires_grad_(False)
    for p in network.value_head.parameters():
        p.requires_grad_(True)
    x, targets = data["obs"], data["outcome"].to(device)
    uses_path = network.value_path
    if uses_path and "path" not in data:
        raise ValueError("A path-aware value head needs path features in the calibration data")
    # Path features are fixed per state; only the left-right reflection keeps both goal rows, so a
    # path-aware head trains on the identity and that reflection alone.
    reflections = ((False, False), (True, False)) if uses_path else ((False, False), (True, False), (False, True), (True, True))
    # Hidden and path-only features fit in memory; conv features are computed per batch.
    cache = network.value_source not in ("conv", "tower")

    def features_for(ids, reflection):
        fx, fy = reflections[reflection]
        rows = ids.cpu()
        with torch.no_grad():
            obs, _, _ = reflect_examples(x[rows].to(device), data["legal"][rows].to(device), data["pi"][rows].to(device), fx, fy)
            return network.value_features(obs, data["path"][rows].to(device) if uses_path else None)

    if cache:
        with meter.measure("calibration_features_seconds"):
            everything = torch.arange(len(x), device=device)
            cached = [torch.cat([features_for(everything[s:s + 512], r) for s in range(0, len(x), 512)])
                      for r in range(len(reflections))]
        features_for = lambda ids, reflection: cached[reflection][ids]  # noqa: E731

    def predict(ids):
        return torch.cat([network.value_head(features_for(ids[s:s + 4096], 0)).squeeze(-1).tanh()
                          for s in range(0, len(ids), 4096)])
    train_ids = torch.where(~validation)[0].to(device)
    val_ids = torch.where(validation)[0].to(device)
    mean = float(targets[train_ids].mean())
    optimizer = torch.optim.AdamW(network.value_head.parameters(), lr=config["calibration_lr"],
                                  weight_decay=config.get("calibration_weight_decay", 0.))
    best, selected_epoch, history = float("inf"), 0, []
    best_state = copy.deepcopy(network.value_head.state_dict())
    updates = 0
    for epoch in range(config["calibration_epochs"] + 1):
        if epoch:
            order = train_ids[torch.randperm(len(train_ids), device=device)]
            with meter.measure("calibration_update_seconds"):
                for offset in range(0, len(order), 512):
                    ids = order[offset:offset + 512]
                    pred = network.value_head(features_for(ids, updates % len(reflections))).squeeze(-1).tanh()
                    loss = (pred - targets[ids]).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(network.value_head.parameters(), 1.)
                    optimizer.step()
                    updates += 1
        with torch.no_grad():
            prediction = predict(val_ids)
            metrics = value_metrics(prediction, targets[val_ids], mean)
        history.append({"epoch": epoch, **metrics})
        if metrics["mse"] < best:
            best, selected_epoch = metrics["mse"], epoch
            best_state = copy.deepcopy(network.value_head.state_dict())
    network.value_head.load_state_dict(best_state)
    fallback = None
    # A failed fit must not turn arbitrary predictions into search evidence.
    reference = min(history[0]["zero_mse"], history[0]["train_mean_mse"])
    if selected_epoch == 0 or best >= reference:
        fallback = "training_outcome_mean" if history[0]["train_mean_mse"] < history[0]["zero_mse"] else "zero"
        with torch.no_grad():
            for p in network.value_head.parameters():
                p.zero_()
            value_output_layer(network.value_head).bias.fill_(float(np.arctanh(np.clip(mean, -.999, .999))) if fallback == "training_outcome_mean" else 0.)
    with torch.no_grad():
        final = value_metrics(predict(val_ids), targets[val_ids], mean)
    assert actor_hash(network) == before, "Calibration modified the policy"
    for p in network.parameters():
        p.requires_grad_(True)
    return {"selected_epoch": selected_epoch, "fallback": fallback, "heldout": final,
        "train_examples": len(train_ids), "validation_examples": len(val_ids),
        "train_games": len(data["episode"][~validation].unique()),
        "validation_games": len(data["episode"][validation].unique()),
        "gradient_updates": updates, "actor_sha256": before, "history": history,
        "value_arch": network.value_arch, "value_parameters": sum(p.numel() for p in network.value_head.parameters())}


def heldout_value(network, data, device):
    """Value metrics of ``network``'s own head on the withheld calibration games (see calibrate)."""
    validation = data["episode"] % 5 == 0
    ids = torch.where(validation)[0]
    train_mean = float(data["outcome"][~validation].mean())
    with torch.no_grad():
        pred = torch.cat([network.value_head(network.value_features(
            data["obs"][ids[s:s + 4096]].to(device),
            data["path"][ids[s:s + 4096]].to(device) if network.value_path else None)).squeeze(-1).tanh()
            for s in range(0, len(ids), 4096)])
    return value_metrics(pred, data["outcome"][ids].to(device), train_mean)


STORED_KEYS = ("obs", "legal", "pi", "path", "distance", "outcome", "episode")
# Stored games joined with new ones are renumbered past any new episode, so the withheld split stays whole games.
STORED_EPISODE_OFFSET = 10 ** 7


def stored_rows(files, optional=()):
    """Rows of stored training-data batch files; ``optional`` keys are kept when every file has them."""
    batches = [torch.load(p, map_location="cpu") for p in files]
    keys = STORED_KEYS + tuple(k for k in optional if all(k in b for b in batches))
    return {k: torch.cat([b[k] for b in batches]) for k in keys}, batches


def train_students(network, data, config, cfg, device, meter, totals, students):
    reports = []
    for index, student in enumerate(config["students"]):
        torch.manual_seed(cfg.seed + index)
        channels = STUDENT_INPUTS[student.get("input", "board")]
        model = widen_input(network, channels)
        reports.append(distill(model, student_data(data, channels, student.get("target", "puct")), student, cfg.batch_size,
                               config.get("weight_decay", 1e-4), device, meter,
                               random.Random(config["batch_seed"] + index)))
        reports[-1]["input"] = student.get("input", "board")
        reports[-1]["target"] = student.get("target", "puct")
        students[student["name"]] = (model.eval(), reports[-1])
        totals["distillation_gradient_updates"] += reports[-1]["gradient_updates"]
    return reports


def distill_stored(network, config, cfg, output, metrics_path, save, saved, meter, device, initial_actor, start, students):
    """Distillation on stored teacher games (``distillation_data``: training-data batch files of an earlier
    distillation Job whose teacher is this run's parent) instead of new games. The source Job's episode numbers
    keep the withheld validation games whole."""
    data, batches = stored_rows(config["distillation_data"], optional=("pi_gumbel",))
    if not len(data["episode"]):
        raise ValueError("distillation_data holds no positions")
    games = len(data["episode"].unique())
    totals = Counter(games=games, training_examples=len(data["episode"]))
    reports = train_students(network, data, config, cfg, device, meter, totals, students)
    for report in reports:
        report["source"] = {"files": len(batches), "games": games, "positions": len(data["episode"])}
    write_json(output / "distillation.json", reports)
    row = {"episode": cfg.episodes, "updates": totals["distillation_gradient_updates"], "totals": dict(totals),
           "gpu_cuda_event_seconds": dict(meter.seconds), "seconds": time.monotonic() - start}
    metrics_path.write_text(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
    for name, (model, report) in students.items():
        save(cfg.episodes, model=model, name=name, distillation_report=report, totals=totals)
    assert actor_hash(network) == initial_actor, "Distillation modified the teacher"
    return {"status": "complete", "episodes": cfg.episodes, "gradient_updates": totals["distillation_gradient_updates"],
        "totals": dict(totals), "checkpoints": saved, "actor_sha256": actor_hash(network),
        "student_actor_sha256": {name: actor_hash(model) for name, (model, _) in students.items()},
        "initial_actor_sha256": initial_actor, "gpu_cuda_event_seconds": dict(meter.seconds),
        "training_seconds": time.monotonic() - start, "diagnosis_seconds": 0., "total_wall_seconds": time.monotonic() - start}


def calibrate_stored(network, parent_head, config, output, metrics_path, save, saved, meter, device, initial_actor, start):
    """Value calibration on stored game rows (``calibration_data``: training-data batch files of earlier Jobs, e.g. a
    distillation teacher's PUCT/Gumbel search games) instead of new policy-sampled games. Episode numbers stay
    those of the source games, so the withheld validation games are whole games as in ``calibrate``."""
    data, batches = stored_rows(config["calibration_data"])
    games = len(data["episode"].unique())
    if not len(data["episode"]):
        raise ValueError("calibration_data holds no positions")
    data = student_data(data, network.in_channels)
    report = calibrate(network, data, config, device, meter)
    if parent_head is not None:
        report["parent_head_heldout"] = heldout_value(parent_head, data, device)
    report["source"] = {"files": len(batches), "games": games, "positions": len(data["episode"])}
    write_json(output / "calibration.json", report)
    totals = Counter(games=games, training_examples=len(data["episode"]), calibration_gradient_updates=report["gradient_updates"])
    row = {"episode": games, "updates": report["gradient_updates"], "totals": dict(totals),
           "gpu_cuda_event_seconds": dict(meter.seconds), "seconds": time.monotonic() - start}
    metrics_path.write_text(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
    save(games, report, totals=totals, steps=report["gradient_updates"])
    return {"status": "complete", "episodes": games, "gradient_updates": report["gradient_updates"], "totals": dict(totals),
        "checkpoints": saved, "actor_sha256": actor_hash(network), "student_actor_sha256": {},
        "initial_actor_sha256": initial_actor, "gpu_cuda_event_seconds": dict(meter.seconds),
        "training_seconds": time.monotonic() - start, "diagnosis_seconds": 0., "total_wall_seconds": time.monotonic() - start}


def train_alphazero(cfg, config, output, checkpoint_callback):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = random.Random(config["batch_seed"])
    device, meter = cfg.device, ComputeMeter(cfg.device)
    if config.get("value_reset") and config["phase"] != "calibration":
        raise ValueError("value_reset applies to the calibration phase only")
    network = initialize(config["parent_checkpoint"], config["parent_sha256"], config.get("value_arch"),
                         reset_value=bool(config.get("value_reset"))).to(device).eval()
    # The parent's own value head, scored on the same validation games (value_reset replaces it).
    parent_head = initialize(config["parent_checkpoint"], config["parent_sha256"]).to(device).eval() \
        if config.get("value_reset") else None
    initial_actor = actor_hash(network)
    if config["phase"] not in {"calibration", "selfplay", "distillation"}:
        raise ValueError(f"Unknown AlphaZero-lite phase {config['phase']!r}")
    calibration_mode = config["phase"] == "calibration"
    # Distillation: the parent (actor + calibrated value) searches as a fixed teacher; students
    # learn only the visit distributions after all games are collected.
    distillation_mode = config["phase"] == "distillation"
    if distillation_mode:
        names = [s["name"] for s in config.get("students", [])]
        if not names or len(set(names)) != len(names):
            raise ValueError("Distillation needs students with unique names")
        if list(config["checkpoint_episodes"]) != [cfg.episodes]:
            raise ValueError("Distillation saves students only after the last game")
        for student in config["students"]:
            if student.get("input", "board") not in STUDENT_INPUTS:
                raise ValueError(f"Unknown student input {student.get('input')!r}; known: {sorted(STUDENT_INPUTS)}")
            if STUDENT_INPUTS[student.get("input", "board")] < network.in_channels:
                raise ValueError("A student cannot read fewer planes than its teacher")
            if student.get("target", "puct") not in STUDENT_TARGETS:
                raise ValueError(f"Unknown student target {student.get('target')!r}; known: {STUDENT_TARGETS}")
            check_student(student)
            if student.get("target", "puct") == "gumbel" and config.get("targets") is None \
                    and not config.get("distillation_data"):
                raise ValueError("A Gumbel-target student needs alphazero.targets (the teacher must run both searches)")
        target_settings(config)
    elif network.in_channels != CNN_CHANNELS and not calibration_mode:
        # Self-play trains on the stored v1 planes only; calibration adds the stored distance planes.
        raise ValueError("Distance-plane (dqn_obs_cnn_v2) networks are supported in distillation and calibration only")
    if not calibration_mode:
        parent = load_checkpoint(config["parent_checkpoint"])
        if parent.eval_summary.get("value_head_status") not in {"calibrated", "trained"}:
            raise ValueError("Self-play must start from an outcome-calibrated value head")
    starts = None
    if config.get("start_positions") is not None:
        spec = config["start_positions"]
        if not isinstance(spec, dict) or set(spec) != {"path", "sha256", "fraction"} \
                or isinstance(spec["fraction"], bool) or not 0 < float(spec["fraction"]) <= 1:
            raise ValueError("start_positions must be {path, sha256, fraction} with fraction in (0, 1]")
        starts = load_start_positions(spec["path"], spec["sha256"])
    backend = search_backend(config)
    workers = selfplay_workers(config, calibration_mode or distillation_mode)
    calibration_search = bool(config.get("calibration_search"))
    if calibration_search and not calibration_mode:
        raise ValueError("calibration_search applies to the calibration phase only")
    if calibration_search and config.get("value_reset"):
        # The search games would be played with the fresh, untrained head.
        raise ValueError("calibration_search plays with the parent's value head; it cannot be combined with value_reset")
    if starts is not None and config.get("calibration_data") and not calibration_search:
        raise ValueError("start_positions needs games to play; stored calibration_data alone plays none")
    write_json(output / "initialization.json", {"parent_sha256": config["parent_sha256"],
        "actor_sha256": initial_actor, "value_head_zero_at_start": calibration_mode,
        "value_reset": bool(config.get("value_reset")), "value_arch": network.value_arch,
        "search_backend": backend, "selfplay_workers": workers,
        "selfplay_device": config.get("selfplay_device", str(device)), "parameters": sum(p.numel() for p in network.parameters())})
    optimizer = torch.optim.AdamW(network.parameters(), lr=cfg.lr, weight_decay=config.get("weight_decay", 1e-4))
    totals, visited, replay, updates, saved = Counter(), set(), None, 0, []
    start = time.monotonic()
    diagnosis_seconds = 0.
    (output / "training-data").mkdir()
    metrics_path = output / "az-metrics.jsonl"
    calibration_rows = []
    students = {}

    def save(episode, calibration_report=None, model=None, name=None, distillation_report=None, totals=totals, steps=None):
        nonlocal diagnosis_seconds
        model = network if model is None else model
        path = output / "checkpoints" / (f"ep{episode:05d}-{name}.pt" if name else f"ep{episode:05d}.pt")
        steps = steps if steps is not None else distillation_report["gradient_updates"] if distillation_report else updates
        summary = {"output_semantics": "policy_logits", "value_semantics": "current_player_terminal_outcome",
            # A distilled student keeps the parent's calibrated value head byte for byte.
            "value_head_status": "calibrated" if calibration_mode or distillation_mode else "trained",
            "search": {**config["search"], "noise_fraction": 0.}, "parent_sha256": config["parent_sha256"],
            "initial_actor_sha256": initial_actor, "totals": dict(totals), "gradient_updates": steps,
            "value_calibration": calibration_report}
        if distillation_report:
            summary["policy_distillation"] = {k: v for k, v in distillation_report.items() if k != "history"}
        save_checkpoint(path, model, model_arch="cnn", algorithm="value_calibration" if calibration_mode else "alphazero_lite",
            agent_id=cfg.agent_id, training_step=steps, episode_count=episode, optimizer=None if distillation_mode else optimizer,
            device=device, reward_mode="terminal", eval_summary=summary)
        saved.append(str(path))
        before = time.monotonic()
        with torch.random.fork_rng(devices=[torch.device(device).index or 0] if str(device).startswith("cuda") else []):
            checkpoint_callback(path, summary)
        diagnosis_seconds += time.monotonic() - before

    if config.get("distillation_data"):
        if not distillation_mode:
            raise ValueError("distillation_data applies to the distillation phase only")
        return distill_stored(network, config, cfg, output, metrics_path, save, saved, meter, device, initial_actor,
                              start, students)
    stored = None
    if config.get("calibration_data"):
        if not calibration_mode:
            raise ValueError("calibration_data applies to the calibration phase only")
        if calibration_search:
            # New search games are played and the stored rows join them at the final fit.
            stored, _ = stored_rows(config["calibration_data"])
            stored["episode"] = stored["episode"] + STORED_EPISODE_OFFSET
        else:
            return calibrate_stored(network, parent_head, config, output, metrics_path, save, saved, meter, device,
                                initial_actor, start)
    tasks = [(first, min(config["games_per_batch"], cfg.episodes - first))
             for first in range(0, cfg.episodes, config["games_per_batch"])]
    # Stop exactly at prespecified checkpoint boundaries.
    if any(first < cp < first + count for first, count in tasks for cp in config["checkpoint_episodes"]):
        raise ValueError("Checkpoint episodes must align with collection batches")
    stream = collected(network, config, tasks, device, meter, calibration=calibration_mode, starts=starts,
                       search=not calibration_mode or calibration_search)
    # closing: an error mid-run stops the worker pool at once.
    with closing(stream), gzip.open(output / "training-games.jsonl.gz", "wt") as games_file, \
            metrics_path.open("w") as metrics_file:
        for first, count in tasks:
            batch, counters, traces, keys = next(stream)
            for key, value in counters.items():
                if key == "max_search_depth":
                    totals[key] = max(totals[key], value)
                else:
                    totals[key] += value
            visited.update(keys)
            for trace in traces:
                games_file.write(json.dumps(trace) + "\n")
            games_file.flush()
            torch.save(batch, output / "training-data" / f"games{first+1:05d}-{first+count:05d}.pt")
            policy_loss_mean, value_loss_mean = 0., 0.
            if calibration_mode or distillation_mode:
                calibration_rows.append(batch)
            else:
                replay = batch if replay is None else {k: torch.cat((replay[k], v))[-config["replay_capacity"]:] for k, v in batch.items()}
                with meter.measure("joint_update_seconds"):
                    for _ in range(config["updates_per_batch"]):
                        ids = torch.randint(len(replay["obs"]), (cfg.batch_size,))
                        x, legal, pi = [replay[k][ids].to(device) for k in ("obs", "legal", "pi")]
                        flip_x, flip_y = rng.random() < .5, rng.random() < .5
                        # Path features only survive the left-right reflection (see calibrate).
                        x, legal, pi = reflect_examples(x, legal, pi, flip_x, flip_y and not network.value_path)
                        target = replay["outcome"][ids].to(device)
                        path = replay["path"][ids].to(device) if network.value_path else None
                        logits, value = network.forward_policy_value(x, path)
                        loss, pl, vl = policy_value_loss(logits, value, legal, pi, target, config.get("value_weight", 1.))
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(network.parameters(), cfg.grad_clip_norm)
                        optimizer.step()
                        policy_loss_mean += float(pl.detach()) / config["updates_per_batch"]
                        value_loss_mean += float(vl.detach()) / config["updates_per_batch"]
                        updates += 1
            episode = first + count
            report = None
            if calibration_mode and episode == cfg.episodes:
                parts = calibration_rows + ([stored] if stored is not None else [])
                keys = STORED_KEYS if stored is not None else tuple(batch)
                data = student_data({k: torch.cat([b[k] for b in parts]) for k in keys}, network.in_channels)
                if parent_head is None:
                    # Without value_reset the head being refitted is the parent's: score it before the fit.
                    initial_heldout = heldout_value(network, data, device)
                report = calibrate(network, data, config, device, meter)
                if parent_head is None:
                    report["parent_head_heldout"] = initial_heldout
                if parent_head is not None:
                    report["parent_head_heldout"] = heldout_value(parent_head, data, device)
                report["source"] = {"new_games": len(torch.cat([b["episode"] for b in calibration_rows]).unique()),
                    "stored_games": 0 if stored is None else len(stored["episode"].unique()),
                    "stored_positions": 0 if stored is None else len(stored["episode"]),
                    "mined_starts": totals["mined_starts"]}
                updates = report["gradient_updates"]
                totals["calibration_gradient_updates"] = updates
                write_json(output / "calibration.json", report)
            if distillation_mode and episode == cfg.episodes:
                data = {k: torch.cat([b[k] for b in calibration_rows]) for k in batch}
                reports = train_students(network, data, config, cfg, device, meter, totals, students)
                write_json(output / "distillation.json", reports)
            row = {"episode": episode, "updates": updates, "totals": dict(totals),
                "policy_loss": policy_loss_mean, "value_loss": value_loss_mean,
                "replay_size": len(replay["obs"]) if replay is not None else 0,
                "gpu_cuda_event_seconds": dict(meter.seconds), "seconds": time.monotonic() - start - diagnosis_seconds,
                # Self-play: both seats are the network, so there is no learner win / loss rate.
                **window_rates(games=counters["games"], truncated=counters["ply_limit"], decisions=counters["env_plies"],
                               repeated=counters["repeated_positions"], wall_decisions=counters["wall_actions"],
                               lengths=[len(trace["actions"]) for trace in traces])}
            if not calibration_mode and not distillation_mode:
                row["loss"] = policy_loss_mean + config.get("value_weight", 1.) * value_loss_mean
            metrics_file.write(json.dumps(row) + "\n")
            metrics_file.flush()
            print(json.dumps(row), flush=True)
            if episode in config["checkpoint_episodes"]:
                if distillation_mode:
                    for name, (model, distillation_report) in students.items():
                        save(episode, model=model, name=name, distillation_report=distillation_report)
                else:
                    save(episode, report)
        write_json(output / "training-state-keys.json", sorted(visited))
    if distillation_mode:
        assert actor_hash(network) == initial_actor, "Distillation modified the teacher"
    if not calibration_mode and not distillation_mode:
        torch.save({"network": network.state_dict(), "optimizer": optimizer.state_dict(), "replay": replay,
            "updates": updates, "torch_rng": torch.random.get_rng_state(), "batch_rng": rng.getstate()}, output / "training-state.pt")
    return {"status": "complete", "episodes": cfg.episodes, "gradient_updates": updates, "totals": dict(totals),
        "checkpoints": saved, "actor_sha256": actor_hash(network),
        "student_actor_sha256": {name: actor_hash(model) for name, (model, _) in students.items()}, "initial_actor_sha256": initial_actor,
        "gpu_cuda_event_seconds": dict(meter.seconds), "training_seconds": time.monotonic() - start - diagnosis_seconds,
        "diagnosis_seconds": diagnosis_seconds, "total_wall_seconds": time.monotonic() - start}
