"""Versioned probe suites: content, engine-checked expectations, publication and evaluation."""
import json
from pathlib import Path
import tempfile
import unittest

from quoridor_engine import Player

from agent_system.analysis.state import ENGINE, Position, build_state, distances, wire_action
from agent_system.evaluation import probes


class ProbeTests(unittest.TestCase):
    def test_immediate_win_v1_is_the_historical_diagnosis_set(self):
        suite = probes.build('immediate-win', 'v1')
        old = [Position(pawns=((x, 7), (4, 3)) if seat == 1 else ((4, 5), (x, 1)), turn=seat).model_dump(mode='json')
               for seat in (1, 2) for x in range(9)]
        self.assertEqual([p['position'] for p in suite['positions']], old)
        self.assertEqual(suite['sha256'], probes.build('immediate-win', 'v1')['sha256'])

    def test_must_block_positions_are_engine_checked_threats_with_a_block(self):
        suite = probes.build('must-block', 'v1')
        self.assertGreaterEqual(len(suite['positions']), 12)
        for row in suite['positions']:
            position = Position.model_validate(row['position'])
            state = build_state(position)
            outcomes = [probes._opponent_wins_next(ENGINE.apply_action(state, a), position.turn) for a in ENGINE.legal_actions(state)]
            self.assertTrue(any(outcomes) and not all(outcomes), row['id'])

    def test_evaluation_checks_the_expectation(self):
        def winner(state):
            return probes._winning_moves(state, 1 if str(state.current_player).endswith('1') else 2)[0]

        def blocker(state):
            seat = 1 if str(state.current_player).endswith('1') else 2
            return next(a for a in ENGINE.legal_actions(state) if not probes._opponent_wins_next(ENGINE.apply_action(state, a), seat))

        def first_pawn(state):
            return next(a for a in ENGINE.legal_actions(state) if a.kind == 'MovePawn')
        immediate, block = probes.build('immediate-win', 'v1'), probes.build('must-block', 'v1')
        self.assertEqual(probes.evaluate(immediate, winner)['passed'], 18)
        result = probes.evaluate(block, blocker)
        self.assertEqual((result['passed'], result['sha256']), (result['count'], block['sha256']))
        self.assertLess(probes.evaluate(block, first_pawn)['passed'], result['count'])

    def test_publication_is_write_once_and_load_checks_the_hash(self):
        with tempfile.TemporaryDirectory() as root:
            target = probes.publish(root, 'must-block', 'v1')
            self.assertEqual(probes.publish(root, 'must-block', 'v1'), target)
            self.assertEqual(probes.load(root, 'must-block', 'v1')['sha256'], probes.build('must-block', 'v1')['sha256'])
            data = json.loads(target.read_text())
            data['positions'] = data['positions'][1:]
            target.chmod(0o644)
            target.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                probes.load(root, 'must-block', 'v1')
            with self.assertRaises(ValueError):
                probes.publish(root, 'must-block', 'v1')

    def test_human_barrier_v1_replays_the_game_with_labels_and_mirrors(self):
        suite = probes.build('human-barrier', 'v1')
        self.assertEqual(suite['expectation'], 'value')
        rows = {r['id']: r for r in suite['positions']}
        self.assertEqual(len(rows), 22)
        self.assertEqual([rows[f'ply{p}']['value'] for p in (17, 18, 25, 26)], [1, -1, 1, -1])
        self.assertNotIn('value', rows['ply16'])
        self.assertEqual(rows['ply16']['avoid'], [{'type': 'vertical', 'target': [4, 5], 'player': 2}])
        self.assertEqual(rows['ply16-mirror']['avoid'], [{'type': 'vertical', 'target': [3, 5], 'player': 2}])
        state = ENGINE.initial_state()  # the whole recorded game is legal and the human (P1) wins
        for ply, token in enumerate(probes.HUMAN_BARRIER_GAME, 1):
            state = ENGINE.apply_action(state, probes.parse_move(token, 1 if ply % 2 else 2).engine_action())
        self.assertEqual(ENGINE.winner(state), Player.P1)
        for ident, row in rows.items():
            position = Position.model_validate(row['position'])
            state = build_state(position)
            if ident.endswith('-mirror'):
                original = build_state(Position.model_validate(rows[ident[:-len('-mirror')]]['position']))
                self.assertEqual(distances(state), distances(original), ident)
            legal = [wire_action(a) for a in ENGINE.legal_actions(state)]
            for move in row.get('avoid', []):
                self.assertIn(move, legal, ident)
        self.assertEqual(distances(build_state(Position.model_validate(rows['ply19']['position']))), [7, 3])

    def test_action_evaluation_refuses_a_value_suite(self):
        with self.assertRaises(ValueError):
            probes.evaluate(probes.build('human-barrier', 'v1'), lambda state: None)


if __name__ == '__main__':
    unittest.main()
