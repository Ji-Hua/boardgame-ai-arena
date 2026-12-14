"""The processes that compute. They are separate from the web server, so that a long search never slows a page down.

A player is told by the same fields as in the table players, plus the files of its models and what the network's outputs mean.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
import json
import multiprocessing
import os
import threading

PROCESSES = int(os.environ.get('LAB_PROCESSES', '3'))
KEPT = 32  # answers; a review asks for the same scan twice, and people go back and forth between moves


@lru_cache(maxsize=6)
def _net(path):
    from . import nets
    return nets.load(path)


def _start():
    os.nice(5)
    import torch
    torch.set_num_threads(1)  # a search spends half its time in the engine: several processes use the cores better than threads


def think(player, moves, plies):
    """What a player thinks before each of these plies (0: before the first move) of a game. -> [Thought]"""
    from . import rules, think
    states = rules.states(moves[:max(plies)])
    states = [states[i] for i in plies]
    if player['kind'] == 'minimax':
        return [think.minimax(s, player['depth']) for s in states]
    if player['kind'] == 'greedy':
        return [think.greedy(s) for s in states]
    value = player['value']
    mind = think.Mind(_net(player['path']), value if value in (None, 'path-v1') else _net(value), player['mirror'])
    return think.search(mind, states, player['search'], player['simulations']) if player['search'] else think.direct(mind, states, player['q_values'])


class Worker:
    """Starts its processes with the first question. Keeps the latest answers; a question that is already being answered is not computed twice."""

    def __init__(self, processes=PROCESSES):
        self.processes, self.pool, self.lock, self.answers = processes, None, threading.Lock(), OrderedDict()

    def think(self, player, moves, plies):
        plies = list(plies)
        key = (json.dumps(player, sort_keys=True), tuple(moves[:max(plies)]), tuple(plies))
        with self.lock:
            if key not in self.answers:
                if self.pool is None:
                    context = multiprocessing.get_context('forkserver')
                    context.set_forkserver_preload(['server.play.nets', 'server.play.think'])  # PyTorch is in memory once
                    self.pool = ProcessPoolExecutor(self.processes, context, _start)
                n = min(self.processes, len(plies))
                self.answers[key] = [self.pool.submit(think, player, list(moves), plies[i::n]) for i in range(n)]  # neighbouring positions cost about the same
                while len(self.answers) > KEPT:
                    self.answers.popitem(last=False)
            self.answers.move_to_end(key)
            parts = self.answers[key]
        try:
            out = [None] * len(plies)
            for i, part in enumerate(parts):
                out[i::len(parts)] = part.result(timeout=600)
            return out
        except Exception as error:
            with self.lock:
                self.answers.pop(key, None)
                if isinstance(error, BrokenProcessPool):  # one was killed, for example for lack of memory: the next question starts new ones
                    self.pool = None
            raise

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            for process in multiprocessing.active_children():
                process.terminate()  # an answer nobody waits for any more
