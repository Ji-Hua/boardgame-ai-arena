"""State backup: consistent SQLite copies while a writer holds the database, manifest, retention, remote mirror."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('backup_state', ROOT / 'scripts' / 'backup_state.py')
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


class BackupStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / 'data'
        (self.data / 'games').mkdir(parents=True)
        self.db = sqlite3.connect(self.data / 'games' / 'games.sqlite')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('create table games (id integer primary key, actions text)')
        self.db.executemany('insert into games (actions) values (?)', [('[]',)] * 3)
        self.db.commit()
        self.addCleanup(self.db.close)

    def run_backup(self, *extra):
        return backup.main(['--role', 'dev', '--data-root', str(self.data), '--dest', str(self.root / 'backups'),
                            '--host', 'h', *extra])

    def snapshots(self, base=None):
        base = base or self.root / 'backups' / 'h'
        return sorted(p for p in base.iterdir() if (p / 'manifest.json').exists())

    def test_snapshot_copies_committed_rows_while_a_writer_is_open_and_records_hashes(self):
        self.db.execute("insert into games (actions) values ('uncommitted')")  # open write transaction
        self.run_backup()
        snap, = self.snapshots()
        copy = sqlite3.connect(snap / 'games' / 'games.sqlite')
        self.assertEqual(copy.execute('select count(*) from games').fetchone()[0], 3)
        copy.close()
        manifest = json.loads((snap / 'manifest.json').read_text())
        entry = manifest['files'][0]
        self.assertEqual((entry['path'], entry['integrity']), ('games/games.sqlite', 'ok'))
        self.assertEqual(entry['sha256'], backup.sha256(snap / 'games' / 'games.sqlite'))

    def test_retention_and_remote_mirror(self):
        base = self.root / 'backups' / 'h'
        base.mkdir(parents=True)
        for stamp in ('20260101T000000Z', '20260102T000000Z'):
            (base / stamp).mkdir()
            (base / stamp / 'manifest.json').write_text('{}')
        (base / 'unrelated').mkdir()
        remote = self.root / 'remote'
        remote.mkdir()
        self.run_backup('--keep', '2', '--remote', str(remote))
        names = [p.name for p in self.snapshots()]
        self.assertEqual(len(names), 2)
        self.assertEqual(names[0], '20260102T000000Z')
        self.assertTrue((base / 'unrelated').exists())
        self.assertEqual([p.name for p in self.snapshots(remote / 'h')], names)

    def test_missing_optional_files_are_recorded(self):
        (self.data / 'games' / 'games.sqlite').rename(self.data / 'games' / 'other.sqlite')
        self.run_backup()
        snap, = self.snapshots()
        self.assertTrue(json.loads((snap / 'manifest.json').read_text())['files'][0]['missing'])


if __name__ == '__main__':
    unittest.main()
