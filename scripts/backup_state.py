"""Back up platform state that exists only once, and copy it to the other host.

Each run writes ``<dest>/<host>/<UTC stamp>/`` with:
  * consistent copies of the role's SQLite databases (SQLite online backup API, safe while services write),
    each checked with ``PRAGMA integrity_check``;
  * copies of the role's small state files;
  * ``manifest.json``: source path, size, SHA-256 and integrity result of every file.
Only the newest ``--keep`` snapshots made by this script are kept. ``--artifacts`` additionally keeps an
incremental mirror of the MLflow artifact tree in ``<dest>/<host>/mlflow-artifacts`` (artifacts are
write-once). ``--remote user@host:dir`` then mirrors ``<dest>/<host>/`` to ``dir/<host>/`` on the other
machine (the artifact mirror only with ``--remote-artifacts``).

Model checkpoints are not copied: they are immutable, hash-verified in models/verified.json, and the Dev
evidence mirror already holds a second copy. Restore: docs/BACKUP.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys

ROLES = {
    'training': dict(sqlite=['jobs/jobs.sqlite', 'jobs/projects.sqlite', 'mlflow/mlflow.db'],
                     files=['promotions.jsonl', 'catalog-jobs.json', 'models/verified.json'],
                     artifacts='mlflow/artifacts'),
    'dev': dict(sqlite=['games/games.sqlite'], files=[], artifacts=None),
}
ARTIFACTS = 'mlflow-artifacts'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def backup_sqlite(source: Path, target: Path) -> str:
    """Online backup into ``target``; returns the integrity_check result of the copy."""
    src = sqlite3.connect(f'file:{source}?mode=ro', uri=True)
    try:
        dst = sqlite3.connect(target)
        try:
            src.backup(dst)
            result = dst.execute('PRAGMA integrity_check').fetchone()[0]
        finally:
            dst.close()
    finally:
        src.close()
    return result


def snapshot(role: str, data_root: Path, base: Path, stamp: str) -> Path:
    spec = ROLES[role]
    partial = base / f'{stamp}.partial'
    shutil.rmtree(partial, ignore_errors=True)
    entries = []
    for relative in spec['sqlite'] + spec['files']:
        source = data_root / relative
        if not source.exists():
            entries.append(dict(path=relative, missing=True))
            continue
        target = partial / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        entry = dict(path=relative, source=str(source))
        if relative in spec['sqlite']:
            entry['integrity'] = backup_sqlite(source, target)
        else:
            shutil.copy2(source, target)
        entries.append(dict(entry, size=target.stat().st_size, sha256=sha256(target)))
    bad = [e['path'] for e in entries if e.get('integrity') not in (None, 'ok')]
    manifest = dict(role=role, host=socket.gethostname(), created=stamp, data_root=str(data_root), files=entries)
    partial.mkdir(parents=True, exist_ok=True)
    (partial / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if bad:
        raise RuntimeError(f'integrity_check failed for {bad}; snapshot left at {partial}')
    final = base / stamp
    partial.rename(final)
    return final


def prune(base: Path, keep: int) -> list:
    snapshots = sorted(p for p in base.iterdir() if p.is_dir() and (p / 'manifest.json').exists()
                       and p.name[:1].isdigit() and not p.name.endswith('.partial'))
    removed = [p.name for p in snapshots[:-keep]] if keep > 0 else []
    for name in removed:
        shutil.rmtree(base / name)
    return removed


def rsync(source: str, target: str, *extra: str):
    subprocess.run(['rsync', '-a', '--delete', '--timeout=300', *extra, source, target], check=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--role', choices=sorted(ROLES), required=True)
    parser.add_argument('--data-root', type=Path, default=Path('/home/jihua/quoridor-data'))
    parser.add_argument('--dest', type=Path, default=Path.home() / 'quoridor-backups' / 'state')
    parser.add_argument('--host', default=socket.gethostname().split('.')[0])
    parser.add_argument('--keep', type=int, default=14)
    parser.add_argument('--artifacts', action='store_true', help='mirror the MLflow artifact tree locally')
    parser.add_argument('--remote', help='user@host:dir; mirror <dest>/<host>/ to dir/<host>/')
    parser.add_argument('--remote-artifacts', action='store_true', help='include the artifact mirror in --remote')
    args = parser.parse_args(argv)
    base = args.dest / args.host
    base.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    final = snapshot(args.role, args.data_root.resolve(), base, stamp)
    print(f'snapshot {final}')
    removed = prune(base, args.keep)
    if removed:
        print('pruned ' + ' '.join(removed))
    artifacts = ROLES[args.role]['artifacts']
    if args.artifacts and artifacts:
        rsync(f'{args.data_root / artifacts}/', f'{base / ARTIFACTS}/')
        print(f'artifacts mirrored to {base / ARTIFACTS}')
    if args.remote:
        target = f"{args.remote.rstrip('/')}/{args.host}/"
        host, _, directory = target.partition(':')
        if directory:  # remote target: create the directory first (rsync makes only the last level)
            subprocess.run(['ssh', '-o', 'BatchMode=yes', host, 'mkdir', '-p', directory], check=True)
        excludes = [] if args.remote_artifacts else [f'--exclude=/{ARTIFACTS}/']
        rsync(f'{base}/', target, *excludes, '--exclude=*.partial/')
        print(f'copied to {target}')
    return 0


if __name__ == '__main__':
    if os.environ.get('QUORIDOR_LEGACY_OK') != '1':
        raise SystemExit('refused: this repository is the rebuild copy; the old services run only from the original repository (docs/rebuild/README.md)')
    sys.exit(main())
