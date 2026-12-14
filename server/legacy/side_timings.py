"""Time for one move of every kind of network: one thread, CPU time, the same positions for all.

The machine is never idle, and a busy neighbour on the same core can double the time for minutes. So everything is measured
in several rounds that lie far apart, and every position keeps its fastest time.

1. .venv/bin/python -m server.legacy.side_timings > plan.json      which networks and searches, and positions from played games
2. this file inside the old platform image, which has torch and the Rust search: python side_timings.py plan.json out.json
   (mounts: the old data root, and imports/bignet as /bn, imports/capacity as /cap)
"""
import json
import sys
import time

POSITIONS, ROUNDS = 24, 6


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

    best = {}  # {(network, search, simulations): the fastest time of each position}

    def clock(key, function, positions):
        torch.set_num_threads(1)  # again each time: importing capacity.py sets 4, and threads that wait for the one core count as CPU time
        function(positions[0])
        times = []
        for s in positions:
            start = time.process_time()
            function(s)
            times.append(time.process_time() - start)
        best[key] = [min(t) for t in zip(times, best.get(key, times))]
        json.dump([dict(network=n, search=s, simulations=c, ms=sum(t) / len(t) * 1000) for (n, s, c), t in best.items()], open(out_path, 'w'), indent=1)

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

    def network(entry):
        net, name = load(entry), entry['network']
        encode = encode_observation if name.startswith('mlp') else encode_observation_cnn_v2 if ' 11:' in name else encode_observation_cnn

        def direct(s):
            with torch.no_grad():
                logits = net(torch.from_numpy(np.asarray(encode(s), dtype=np.float32))).numpy()
            ids = np.asarray(list(legal_action_ids(engine, s)))
            return ids[int(np.argmax(logits[ids]))]

        searching = net if getattr(net, 'value_head', None) is not None else nets.Mix(net, net) if hasattr(net, 'vhead') else None
        evaluator = searching and TorchEvaluator(searching, 'cpu')
        for search, simulations in entry['ways']:
            if search and searching is None:
                continue
            if not search:
                clock((name, '', 0), direct, states)
            elif search == 'puct':
                clock((name, search, simulations), lambda s: rust.search_batch([s], evaluator, SearchConfig(simulations=simulations)), states[::3 if simulations >= 400 else 1])
            else:
                clock((name, search, simulations), lambda s: rust.gumbel_search_batch([s], evaluator, gumbel.GumbelConfig(simulations=simulations), rngs=[np.random.default_rng(0)]),
                      states[::3 if simulations >= 400 else 1])

    for n in range(ROUNDS):
        for depth in (1, 2, 3):
            clock((f'Minimax D{depth}', '', 0), lambda s: score_position(s, depth), states)
        for entry in work['networks']:
            network(entry)
        print('round', n + 1, {' '.join(map(str, k)): round(sum(t) / len(t) * 1000, 1) for k, t in best.items()}, flush=True)


if __name__ == '__main__':
    measure(*sys.argv[1:]) if len(sys.argv) == 3 else plan()
