"""Gate opening books: deterministic recipe, exclusions, write-once publication against the protocol SHA."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from agent_system.evaluation.arena import books
from agent_system.evaluation.arena.matrix import make_openings, standard_opening


class GateBookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.excluded = self.root / 'old-book.json'
        self.excluded.write_text(json.dumps(dict(book=make_openings(6, 77))))
        self.gate = dict(id='gate-t', book=str(self.root / 'books' / 'gate-t.json'),
                         book_recipe=dict(pairs=8, seed=77, exclude_books=[str(self.excluded)]))

    def test_selection_is_deterministic_and_skips_excluded_and_repeated_geometry(self):
        first, second = books.build(self.gate), books.build(self.gate)
        self.assertEqual(first, second)
        record = json.loads(first)
        hashes = [o['state_hash'] for o in record['book']]
        old = {o['state_hash'] for o in json.loads(self.excluded.read_text())['book']}
        self.assertEqual((len(hashes), len(set(hashes))), (8, 8))
        self.assertFalse(old & set(hashes))
        self.assertNotIn(standard_opening()['state_hash'], hashes)
        self.assertEqual(len({books.geometry_key(o) for o in record['book']}), 8)
        self.assertEqual([o['id'] for o in record['book']], list(range(8)))
        self.assertEqual(record['exclusions']['books'][0]['openings'], 6)
        self.assertGreaterEqual(record['exclusions']['skipped_candidates'], 6)

    def test_publish_writes_once_and_refuses_a_different_book(self):
        expected = hashlib.sha256(books.build(self.gate)).hexdigest()
        with self.assertRaises(ValueError):
            books.publish(dict(self.gate, book_sha256='0' * 64), self.tmp.name)
        self.assertFalse(Path(self.gate['book']).exists())
        path, digest = books.publish(dict(self.gate, book_sha256=expected), self.tmp.name)
        self.assertEqual((digest, path.stat().st_mode & 0o777), (expected, 0o444))
        self.assertEqual(books.publish(dict(self.gate, book_sha256=expected), self.tmp.name)[1], expected)
        with self.assertRaises(ValueError):
            books.publish(dict(self.gate, book_sha256='1' * 64), self.tmp.name)
        with self.assertRaises(ValueError):
            books.publish(dict(self.gate, book='/etc/gate.json'), self.tmp.name)

    def test_dry_run_writes_nothing(self):
        path, digest = books.publish(self.gate, self.tmp.name, dry_run=True)
        self.assertFalse(path.exists())
        self.assertEqual(len(digest), 64)

    def test_published_gates_are_well_formed(self):
        for path in sorted(books.GATES.glob('*.json')):
            gate = json.loads(path.read_text())
            self.assertEqual(gate['id'], path.stem)
            self.assertTrue(gate['agents'])
            if 'book_recipe' in gate:
                # A gate plays the whole recipe book or, for a pilot, a prefix of it (the runner takes the first pairs).
                self.assertEqual(len(gate['book_sha256']), 64)
                self.assertLessEqual(gate['pairs'], gate['book_recipe']['pairs'])
