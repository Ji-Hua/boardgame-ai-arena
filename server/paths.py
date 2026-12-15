"""Where data lives. The old data root is only ever read; everything new is written below NEXT."""
import os
from pathlib import Path

OLD = Path(os.environ.get('QUORIDOR_OLD_DATA', '/home/jihua/quoridor-data'))
NEXT = Path(os.environ.get('QUORIDOR_NEXT_DATA', '/home/jihua/quoridor-next-data'))
DATABASE = NEXT / 'lab.sqlite'
IMPORTS = NEXT / 'imports'

if NEXT.resolve() == OLD.resolve() or OLD.resolve() in NEXT.resolve().parents:
    raise RuntimeError(f'the new data directory {NEXT} must not be inside the old one {OLD}')
