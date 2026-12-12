"""Value suites (``probes`` expectation ``value``): does a network read who is winning, and does its search avoid
the labelled mistakes?

For every position of the suite and every PUCT budget (Rust search, no root noise) the report gives

* ``value``: the network value at the root, from the player to move; ``value_ok`` when its sign matches the
  label (a zero value never matches);
* per budget, ``q``: the backed-up Q of the move the search plays (the root's most visited action) and
  ``q_ok`` when its sign matches the label; ``avoid_ok`` when the played move is not among ``avoid``.

The summary counts passes per check. Labels come from a recorded game and a deep search (see the suite), so a
pass rate is evidence about a known failure, not a strength estimate; a mirrored copy of each position is in the
suite, and ``mirror_agreement`` is the share of pairs whose value signs agree.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_system.analysis.state import Move, Position, build_state, wire_action
from agent_system.evaluation import probes

DEFAULT_SEARCHES = (100, 400)


def _sign_ok(value, label):
    return (value > 0) if label > 0 else (value < 0)


def evaluate(suite, network, searches=DEFAULT_SEARCHES):
    """Score ``network`` (a CNN with a value head) on a value suite with PUCT at each budget in ``searches``."""
    from agent_system.runtime.search import rust
    from agent_system.runtime.search.puct import SearchConfig, TorchEvaluator
    from agent_system.training.dqn.action_space import decode_action_id

    if suite['expectation'] != 'value':
        raise ValueError(f"{suite['name']}/{suite['version']} is not a value suite")
    rows = suite['positions']
    states = [build_state(Position.model_validate(r['position'])) for r in rows]
    evaluator = TorchEvaluator(network)
    items = [dict(id=r['id'], **{k: r[k] for k in ('value', 'avoid') if k in r}, searches={}) for r in rows]
    for budget in searches:
        results = rust.search_batch(states, evaluator, SearchConfig(simulations=int(budget)))
        for item, state, result in zip(items, states, results):
            details = result.details()
            item['network_value'] = float(details['root_value'])
            chosen = details['actions'][0]
            move = wire_action(decode_action_id(chosen['action_index'], state.current_player))
            entry = dict(move=move, q=float(chosen['q']), visits=int(chosen['visits']))
            if 'value' in item:
                entry['q_ok'] = _sign_ok(entry['q'], item['value'])
            if 'avoid' in item:
                entry['avoid_ok'] = Move.model_validate(move) not in [Move.model_validate(m) for m in item['avoid']]
            item['searches'][str(budget)] = entry
    for item in items:
        if 'value' in item:
            item['value_ok'] = _sign_ok(item['network_value'], item['value'])
    labelled = [i for i in items if 'value' in i]
    avoiding = [i for i in items if 'avoid' in i]
    by_id = {i['id']: i for i in items}
    pairs = [(i, by_id[i['id'] + '-mirror']) for i in items if i['id'] + '-mirror' in by_id]
    summary = dict(
        value=dict(passed=sum(i['value_ok'] for i in labelled), count=len(labelled),
                   mean_signed=round(sum(i['value'] * i['network_value'] for i in labelled) / max(len(labelled), 1), 4)),
        searches={str(b): dict(q_passed=sum(i['searches'][str(b)]['q_ok'] for i in labelled), q_count=len(labelled),
                               avoid_passed=sum(i['searches'][str(b)]['avoid_ok'] for i in avoiding), avoid_count=len(avoiding))
                  for b in searches},
        mirror_agreement=round(sum((a['network_value'] > 0) == (b['network_value'] > 0) for a, b in pairs) / len(pairs), 4)
        if pairs else None)
    return dict(name=suite['name'], version=suite['version'], sha256=suite['sha256'], searches=list(searches),
                summary=summary, items=items)


def load_suite(data_root, name, version):
    """The published suite when there is one (hash-checked), else the built-in generator's."""
    if data_root and probes.path(data_root, name, version).is_file():
        return probes.load(data_root, name, version), 'published'
    return probes.build(name, version), 'built-in'


def evaluate_checkpoint(path, suite, searches=DEFAULT_SEARCHES):
    from agent_system.training.dqn.checkpoint import load_checkpoint
    network = load_checkpoint(path).network
    network.eval()
    return evaluate(suite, network, searches)


def format_summary(name, report):
    s = report['summary']
    parts = [f"value {s['value']['passed']}/{s['value']['count']} (signed {s['value']['mean_signed']:+.2f})"]
    for budget, r in s['searches'].items():
        parts.append(f"PUCT{budget} q {r['q_passed']}/{r['q_count']} avoid {r['avoid_passed']}/{r['avoid_count']}")
    parts.append(f"mirror {s['mirror_agreement']}")
    return f"{name}: " + ", ".join(parts)


def main():
    parser = argparse.ArgumentParser(description='Evaluate registered checkpoints on a value probe suite.')
    parser.add_argument('--data-root', default='/home/jihua/quoridor-data')
    parser.add_argument('--suite', default='human-barrier/v1')
    parser.add_argument('--searches', default=','.join(map(str, DEFAULT_SEARCHES)))
    parser.add_argument('--output')
    parser.add_argument('models', nargs='+', help='name=<checkpoint SHA-256>')
    args = parser.parse_args()
    suite, origin = load_suite(args.data_root, *args.suite.split('/', 1))
    searches = [int(b) for b in args.searches.split(',') if b]
    reports = {}
    for item in args.models:
        name, sha = item.split('=', 1)
        reports[name] = dict(model_sha256=sha, **evaluate_checkpoint(Path(args.data_root) / 'models' / f'{sha}.pt', suite, searches))
        print(format_summary(name, reports[name]), flush=True)
    if args.output:
        Path(args.output).write_text(json.dumps(dict(suite_origin=origin, reports=reports), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
