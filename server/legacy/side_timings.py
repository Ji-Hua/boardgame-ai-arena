"""Time for one move of every kind of network: one thread, CPU time, the same positions for all.

1. .venv/bin/python -m server.legacy.side_timings > plan.json      which networks and searches, and positions from played games
2. this file inside the old platform image, which has torch and the Rust search: python side_timings.py plan.json out.json
   (mounts: the old data root, and imports/bignet as /bn, imports/capacity as /cap)
"""
import json
import os
import sys
import time

POSITIONS = 24


def plan():
    from server import db as database, networks
    from server.legacy import read
    db, out, path = database.reader(), {}, '/home/jihua/quoridor-next-data/imports/'
    used = {}
    for r in db.execute("SELECT model, search, simulations FROM players WHERE kind = 'model' AND settings = '{}'"):
        used.setdefault(r['model'], set()).add((r['search'] or '', r['simulations'] or 0))
    for m in db.execute('SELECT * FROM models ORDER BY trained DESC'):
        d = networks.describe(m)
        if d is None or not m['path']:
            continue
        entry = out.setdefault(d['key'], dict(network=d['key'], sha256=m['sha256'], path=m['path'].replace(path + 'bignet', '/bn').replace(path + 'capacity', '/cap'), ways=set()))
        entry['ways'] |= used.get(m['sha256'], set()) | {('', 0)}
        if 'value' in d['key'] and 'two-stage' not in d['key']:
            entry['ways'] |= {('puct', 100), ('puct', 400)}
    games = db.execute("SELECT g.moves, o.moves opening FROM games g JOIN players a ON a.id = g.p1 JOIN openings o ON o.id = g.opening_id WHERE a.model = ? AND a.search IS NULL AND o.moves IS NOT NULL AND length(g.moves) > 50 ORDER BY g.id LIMIT ?",
                       (read.CHAMPION, POSITIONS)).fetchall()
    json.dump(dict(networks=[dict(e, ways=sorted(e['ways'])) for e in out.values()],
                   positions=[list(g['opening'] + g['moves'][:2 * i]) for i, g in enumerate(games)]), sys.stdout, indent=1)  # from the opening to the end game


def measure(plan_path, out_path):
    sys.path[:0] = ['/app', '/bn']
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)  # many old weights are almost zero, and an Intel CPU needs 4 times as long for such numbers
    import nets
    from agent_system.runtime.search import gumbel, rust
    from agent_system.runtime.search.puct import SearchConfig, TorchEvaluator
    from agent_system.runtime.service.agents.minimax_agent import score_position
    from agent_system.training.dqn.action_space import decode_action_id, legal_action_ids
    from agent_system.training.dqn.checkpoint import load_checkpoint
    from agent_system.training.dqn.observation import encode_observation
    from agent_system.training.dqn.observation_cnn import encode_observation_cnn, encode_observation_cnn_v2
    from quoridor_engine import RuleEngine
    engine, work, states, out = RuleEngine.standard(), json.load(open(plan_path)), [], []
    for moves in work['positions']:
        s = engine.initial_state()
        for a in moves:
            s = engine.apply_action(s, decode_action_id(a, s.current_player))
        states.append(s)

    def clock(function, positions):
        function(positions[0])
        times = []
        for s in positions:
            tries = []
            for _ in range(3):  # other programs use the same CPU; the fastest try is the least disturbed
                start = time.process_time()
                function(s)
                tries.append(time.process_time() - start)
            times.append(min(tries))
        return sum(times) / len(times) * 1000

    def load(entry):
        path = entry['path']
        if path.startswith('/bn'):
            return nets.load(path.split('/')[-1][:-3], 'cpu')
        if path.startswith('/cap'):
            # capacity.py imports the reader of the training data, which this image is too old to have and a timing does not need.
            from agent_system.training.dqn import alphazero_lite
            alphazero_lite.stored_rows = getattr(alphazero_lite, 'stored_rows', None)
            return nets.load('cap:' + path.split('/')[-1][:-3], 'cpu')
        return load_checkpoint(path).network.eval()

    if os.path.exists(out_path):  # go on where it stopped
        out = json.load(open(out_path))
    done = {o['network'] for o in out}
    for depth in (1, 2, 3):
        if f'Minimax D{depth}' in done:
            continue
        out.append(dict(network=f'Minimax D{depth}', search='', simulations=0, ms=clock(lambda s: score_position(s, depth), states)))
        print(out[-1], flush=True)
    for entry in work['networks']:
        if entry['network'] in done:
            continue
        net = load(entry)
        encode = encode_observation if entry['network'].startswith('mlp') else encode_observation_cnn_v2 if ' 11:' in entry['network'] else encode_observation_cnn

        def direct(s):
            with torch.no_grad():
                logits = net(torch.from_numpy(np.asarray(encode(s), dtype=np.float32))).numpy()
            ids = np.asarray(list(legal_action_ids(engine, s)))
            return ids[int(np.argmax(logits[ids]))]

        searching = net if getattr(net, 'value_head', None) is not None else nets.Mix(net, net) if hasattr(net, 'vhead') else None
        for search, simulations in entry['ways']:
            if search and searching is None:
                continue
            if not search:
                ms = clock(direct, states)
            elif search == 'puct':
                evaluator = TorchEvaluator(searching, 'cpu')
                ms = clock(lambda s: rust.search_batch([s], evaluator, SearchConfig(simulations=simulations)), states[::3 if simulations >= 400 else 1])
            else:
                evaluator = TorchEvaluator(searching, 'cpu')
                ms = clock(lambda s: rust.gumbel_search_batch([s], evaluator, gumbel.GumbelConfig(simulations=simulations), rngs=[np.random.default_rng(0)]), states[::3 if simulations >= 400 else 1])
            out.append(dict(network=entry['network'], search=search, simulations=simulations, ms=ms))
            print(out[-1], flush=True)
            json.dump(out, open(out_path, 'w'), indent=1)


if __name__ == '__main__':
    measure(*sys.argv[1:]) if len(sys.argv) == 3 else plan()
