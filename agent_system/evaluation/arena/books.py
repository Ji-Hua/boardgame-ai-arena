"""Versioned gate opening books, generated from the recipe recorded in their gate protocol.

A gate protocol (``gates/<id>.json``) with a ``book_recipe`` names its book file (under the data root) and the
file's SHA-256. The book is generated deterministically from the recipe: paired openings from
``make_openings`` with the recipe seed, skipping every opening whose position or board symmetry group appears in
an excluded book, in the excluded training state keys, or earlier in the same book (and the standard opening).
``publish`` writes the file once (read-only) and refuses a result whose SHA-256 differs from the protocol; an
existing file must already hash to it. The release hook ``deploy/release/hooks.d/gate-books.sh`` runs ``main``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

GATES = Path(__file__).resolve().parent / 'gates'
PROTOCOL = 'quoridor-paired-opening-v1'


def file_sha256(path) -> str:
    with open(path, 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def geometry_key(opening) -> str:
    import numpy as np
    from agent_system.evaluation.arena.agents.scorers import _build_state
    from agent_system.training.dqn.demonstrations import symmetry_key
    from agent_system.training.dqn.observation_cnn import encode_observation_cnn
    return symmetry_key(np.asarray(encode_observation_cnn(_build_state(opening['state'])), dtype=np.float32))


def select_openings(pairs: int, seed: int, exclude_books=(), exclude_state_keys=()):
    """``pairs`` openings plus a record of what was excluded (paths with SHA-256 and counts)."""
    from agent_system.evaluation.arena.matrix import make_openings, standard_opening
    seen_hash, seen_geometry, exclusions = set(), set(), dict(books=[], state_keys=[])
    standard = standard_opening()
    seen_hash.add(standard['state_hash'])
    seen_geometry.add(geometry_key(standard))
    for path in exclude_books:
        loaded = json.loads(Path(path).read_text())
        openings = loaded if isinstance(loaded, list) else loaded['book']
        seen_hash.update(o['state_hash'] for o in openings)
        seen_geometry.update(geometry_key(o) for o in openings)
        exclusions['books'].append(dict(path=str(path), sha256=file_sha256(path), openings=len(openings)))
    for path in exclude_state_keys:
        keys = json.loads(Path(path).read_text())
        if not isinstance(keys, list) or any(not isinstance(k, str) or len(k) != 64 for k in keys):
            raise ValueError(f'Invalid training symmetry keys: {path}')
        seen_geometry.update(keys)
        exclusions['state_keys'].append(dict(path=str(path), sha256=file_sha256(path), groups=len(keys)))
    book, offset, skipped = [], 0, 0
    while len(book) < pairs:
        if offset > pairs * 200:
            raise ValueError(f'Only {len(book)} of {pairs} fresh openings after {offset} candidates')
        for opening in make_openings(pairs * 2, seed + offset):
            geometry = geometry_key(opening)
            if opening['state_hash'] in seen_hash or geometry in seen_geometry:
                skipped += 1
                continue
            seen_hash.add(opening['state_hash'])
            seen_geometry.add(geometry)
            opening['id'] = len(book)
            book.append(opening)
            if len(book) == pairs:
                break
        offset += pairs * 2
    exclusions['skipped_candidates'] = skipped
    return book, exclusions


def build(gate: dict) -> bytes:
    from agent_system.evaluation.arena.matrix import stable_hash
    recipe = gate['book_recipe']
    book, exclusions = select_openings(int(recipe['pairs']), int(recipe['seed']), recipe.get('exclude_books', ()),
                                       recipe.get('exclude_state_keys', ()))
    record = dict(gate=gate['id'], protocol=PROTOCOL, recipe=recipe, exclusions=exclusions, book=book,
                  book_hash=stable_hash(book))
    return (json.dumps(record, indent=2, sort_keys=True) + '\n').encode()


def load_gate(identifier: str) -> dict:
    if not isinstance(identifier, str) or not identifier.replace('-', '').isalnum():
        raise ValueError('Invalid gate protocol id')
    return json.loads((GATES / f'{identifier}.json').read_text())


def publish(gate: dict, data_root: str, dry_run: bool = False):
    """Write the gate's book once; return (path, sha256). Never rewrites or accepts a different book."""
    target = Path(gate['book'])
    if not target.resolve().is_relative_to(Path(data_root).resolve()):
        raise ValueError(f'{target} is not under the data root')
    expected = gate.get('book_sha256')
    if target.exists():
        actual = file_sha256(target)
        if expected and actual != expected:
            raise ValueError(f'{target} hashes to {actual}, not the protocol {expected}')
        return target, actual
    data = build(gate)
    actual = hashlib.sha256(data).hexdigest()
    if expected and actual != expected:
        raise ValueError(f"{gate['id']} recipe produced {actual}, not the protocol {expected}; refusing to publish")
    if not dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + '.partial')
        partial.write_bytes(data)
        partial.chmod(0o444)
        partial.rename(target)
    return target, actual


def main(argv=None):
    parser = argparse.ArgumentParser(description='Publish the opening books of gate protocols that carry a recipe.')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--gate', action='append', help='gate id (default: every gate with a book_recipe)')
    parser.add_argument('--dry-run', action='store_true', help='print the SHA-256 a recipe produces without writing')
    args = parser.parse_args(argv)
    gates = [load_gate(g) for g in args.gate] if args.gate else \
        [json.loads(p.read_text()) for p in sorted(GATES.glob('*.json'))]
    for gate in gates:
        if 'book_recipe' not in gate:
            continue
        path, digest = publish(gate, args.data_root, args.dry_run)
        print(f"{gate['id']} {path} {digest}{' (dry run)' if args.dry_run else ''}")


if __name__ == '__main__':
    main()
