"""Games: finding them, and everything about one of them."""
from __future__ import annotations

import json
import time

from .. import db as database
from ..lang import say
from ..play import review, rules
from ..shapes import Game, GameDetail, GameLine, GameList, GamePlayer, Judge, Link, PlayerLine, Position, Review, Thoughts

PAGE = 30
PLAYED = 'play-'  # games with a person, kept in the tables matches and human_games, have ids with this beginning


def players(db):
    """Everyone with games, the strongest first."""
    n = dict(db.execute('SELECT player, sum(games) FROM results WHERE scope = \'all\' GROUP BY player').fetchall())
    return [PlayerLine(id=r['id'], name=r['name'], kind=r['kind'], model=r['model'], search=r['search'], simulations=r['simulations'], elo=r['elo'], games=n[r['id']])
            for r in db.execute('SELECT p.*, r.elo FROM players p LEFT JOIN ratings r ON r.player = p.id ORDER BY r.elo IS NULL, r.elo DESC') if r['id'] in n]


def _names(db):
    return {r['id']: GamePlayer(id=r['id'], name=r['name'], model=r['model']) for r in db.execute('SELECT id, name, model FROM players')}


def listing(db, model=None, player=None, opponent=None, evaluation=None, result=None, page=1):
    """Different games, the newest first. With a model or a player the result is told from its side, otherwise from the first player's."""
    mine = [player] if player else [r['id'] for r in db.execute('SELECT id FROM players WHERE model = ?', (model,))] if model else []
    if (model or player) and not mine:
        return GameList(games=[], total=0, counts={}, page=1, pages=1)
    base, args = ['g.repeat_of IS NULL'], []
    if evaluation:
        base.append('g.evaluation_id = ?')
        args.append(evaluation)
    marks = ','.join('?' * len(mine))
    own = f'g.p1 IN ({marks})' if mine else '1'  # whether the first player is the one we look at
    if mine:
        ways = [f"g.{a} IN ({marks})" + (f' AND g.{b} = ?' if opponent else '') for a, b in (('p1', 'p2'), ('p2', 'p1'))]
        base.append(f"({' OR '.join(ways)})")
        args += 2 * (mine + ([opponent] if opponent else []))
    elif opponent:
        base.append('(g.p1 = ? OR g.p2 = ?)')
        args += [opponent, opponent]
    where, outcome = ' AND '.join(base), f"CASE WHEN g.winner = 0 THEN 'draw' WHEN (g.winner = 1) = ({own}) THEN 'win' ELSE 'loss' END"
    counts = dict(db.execute(f'SELECT {outcome}, count(*) FROM games g WHERE {where} GROUP BY 1', mine + args).fetchall())
    total = counts.get(result, 0) if result else sum(counts.values())
    pages = max(1, -(-total // PAGE))
    page, names = min(max(1, page), pages), _names(db)
    rows = db.execute(f'''SELECT g.*, {outcome} outcome, length(g.moves) + length(o.moves) plies, o.number, e.title, v.result review FROM games g
        JOIN evaluations e ON e.id = g.evaluation_id LEFT JOIN openings o ON o.id = g.opening_id LEFT JOIN reviews v ON v.game = CAST(g.id AS TEXT) AND v.judge = ?
        WHERE {where} {f"AND {outcome} = ?" if result else ''} ORDER BY e.finished DESC, g.id DESC LIMIT ? OFFSET ?''',
        [*mine, review.KEY, *args, *([*mine, result] if result else []), PAGE, (page - 1) * PAGE])
    return GameList(total=total, counts=counts, page=page, pages=pages, games=[GameLine(
        id=str(r['id']), players=[names[r['p1']], names[r['p2']]], winner=r['winner'], ending=r['ending'], plies=r['plies'] or len(r['moves']), opening=r['number'],
        evaluation=Link(id=r['evaluation_id'], name=r['title']), played=None, outcome=r['outcome'] if mine else None,
        reviewed=bool(r['review']), worst=(json.loads(r['review'])['defeat'] or {}).get('worst') if r['review'] else None) for r in rows])


def _person_game(db, row):
    """A record of the old play page -> (players, moves, winner, ending)"""
    record = json.loads(row['record'])
    who = []
    for identity in json.loads(record['identities']):
        found = db.execute("SELECT id, name, model FROM players WHERE model = ? AND search IS NULL AND settings = '{}'", (identity.get('sha256'),)).fetchone() \
            or db.execute('SELECT id, name, model FROM players WHERE model IS NULL AND name = ?', (identity['name'],)).fetchone()
        who.append(GamePlayer(**dict(found)) if found else GamePlayer(id=None, name=say('玩家', 'Player') if identity.get('kind') == 'human' else identity['name'], model=None))
    moves = [rules.number(a['type'], *a['target']) for a in json.loads(record['actions'])]
    return who, moves, record['winner'] or 0, 'goal' if rules.winner(rules.states(moves)[-1]) else 'stopped'


def _match(db, row):
    """A game of the play page -> (players, moves, winner, ending)"""
    from . import matches  # it asks this module how players play
    return matches.players(db, row), list(row['moves']), row['winner'], row['ending'] or 'stopped'


def with_people(db):
    """Games played on the website, the newest first: on this one (matches) and on the old one (human_games).
    Those that were left after a few moves are not worth a line."""
    out, done = [], {tuple(r) for r in db.execute('SELECT game FROM reviews WHERE judge = ?', (review.KEY,))}
    found = [(row['created'], row, _match) for row in db.execute('SELECT * FROM matches')] + [(row['created'], row, _person_game) for row in db.execute('SELECT * FROM human_games')]
    for created, row, read in sorted(found, key=lambda f: -f[0]):
        who, moves, winner, ending = read(db, row)
        if len(moves) >= 10:
            out.append(GameLine(id=PLAYED + row['id'], players=who, winner=winner, ending=ending, plies=len(moves), opening=None, evaluation=None, played=created, outcome=None,
                                reviewed=(PLAYED + row['id'],) in done, worst=None))
    return GameList(games=out, total=len(out), counts={}, page=1, pages=1)


def game(db, id):
    """The bare game -> Game or None"""
    if id.startswith(PLAYED):
        key = id.removeprefix(PLAYED)
        row, read = db.execute('SELECT * FROM matches WHERE id = ?', (key,)).fetchone(), _match
        if row is None:
            row, read = db.execute('SELECT * FROM human_games WHERE id = ?', (key,)).fetchone(), _person_game
        if row is None:
            return None
        who, moves, winner, ending = read(db, row)
        return Game(id=id, players=who, winner=winner, ending=ending, opening=0, book=None, evaluation=None, played=row['created'], moves=moves)
    row = db.execute('''SELECT g.*, o.moves before, o.number, o.book_id, e.title, e.finished FROM games g JOIN evaluations e ON e.id = g.evaluation_id
                        LEFT JOIN openings o ON o.id = g.opening_id WHERE g.id = ?''', (int(id) if id.isdecimal() else -1,)).fetchone()
    if row is None:
        return None
    names, before = _names(db), row['before'] or b''
    return Game(id=id, players=[names[row['p1']], names[row['p2']]], winner=row['winner'], ending=row['ending'], opening=len(before), book=f"{row['book_id']} #{row['number']}" if before else None,
                evaluation=Link(id=row['evaluation_id'], name=row['title']), played=row['finished'], moves=[*before, *row['moves']])


def detail(db, id):
    found = game(db, id)
    if found is None:
        return None
    return GameDetail(**found.model_dump(), positions=[Position(**rules.describe(s)) for s in rules.states(found.moves)],
                      judge=Judge(model=review.JUDGE, name=_judge(db), simulations=review.SCAN, deep=review.DEEP),
                      references=[GamePlayer(**dict(r)) for r in db.execute("SELECT id, name, model FROM players WHERE kind = 'minimax' AND settings = '{}' AND depth > 1 ORDER BY depth")], mistake=review.MISTAKE, blunder=review.BLUNDER)


def _judge(db):
    row = db.execute('SELECT name FROM models WHERE sha256 = ?', (review.JUDGE,)).fetchone()
    return row['name'] if row else review.JUDGE[:12]


def _file(db, sha):
    row = db.execute('SELECT path, output FROM models WHERE sha256 = ?', (sha,)).fetchone()
    if row is None:
        raise LookupError(f'unknown model {sha[:8]}')
    return row


def asked(db, player):
    """A row of players as the worker wants it; LookupError if its choice cannot be repeated."""
    settings = json.loads(player['settings'])
    if player['kind'] == 'random':
        raise LookupError('the moves of this player are drawn at random')
    model = _file(db, player['model']) if player['model'] else None
    value = settings.get('value') or (_file(db, settings['value_model'])['path'] if 'value_model' in settings else None)
    return dict(kind=player['kind'], depth=player['depth'], search=player['search'], simulations=player['simulations'], path=model and model['path'], value=value,
                mirror=bool(settings.get('mirror')), q_values=bool(model) and model['output'] == 'q_values')


def reviewed(db, path, work, id, quick=False):
    """The judge's opinion on every position, from the table or computed now and stored; quick: the first look only. -> Review or None"""
    row = db.execute('SELECT result FROM reviews WHERE game = ? AND judge = ?', (id, review.KEY)).fetchone()
    if row:
        return Review(**json.loads(row['result']))
    found = game(db, id)
    if found is None:
        return None
    judge = dict(kind='model', search='puct', path=_file(db, review.JUDGE)['path'], value=None, mirror=False)
    result = review.review(lambda plies, simulations: work.think(judge | dict(simulations=simulations), found.moves, plies), found.moves, found.opening, found.winner, deep=not quick)
    if quick:
        return Review(**result)
    write = database.writer(path)
    try:
        write.execute('INSERT OR REPLACE INTO reviews VALUES (?, ?, ?, ?)', (id, review.KEY, time.time(), json.dumps(result)))
    finally:
        write.close()
    return Review(**result)


def thoughts(db, work, id, ply, player):
    """What any player thinks of one position of a game. LookupError: there is nothing to think or nobody to ask."""
    found, row = game(db, id), db.execute('SELECT * FROM players WHERE id = ?', (player,)).fetchone()
    if found is None or row is None or not 0 <= ply < len(found.moves):
        raise LookupError('not found')
    who = asked(db, row)
    thought, = work.think(who, found.moves, [ply])
    moves, rank = review.candidates(thought, found.moves[ply], 8)
    return Thoughts(player=Link(id=str(row['id']), name=row['name']), kind='steps' if row['depth'] or row['kind'] == 'greedy' else 'q' if who['q_values'] and not row['search'] else row['search'] or 'policy',
                    value=thought.value, moves=moves, rank=rank)
