"""Cross-game batching of network evaluations for the Rust search (Arena evaluation).

One worker process plays several games at once, one thread per game. A search that needs its leaves evaluated
hands them to the process's ``Batcher`` and waits; once no participating game thread is still running (every one
is waiting for the network, or has finished), all waiting requests on the same network go through one forward
pass. The engine holds the GIL during its calls, so the threads only interleave at these waits.

Results must not depend on which games happen to share a pass. CPU kernels round differently for small batches,
so every pass is padded to at least ``MIN_ROWS`` rows: from that size on, a row's output does not depend on the
other rows or on the batch size. ``Batcher`` checks this once per network on real inputs and refuses to go on if
it does not hold. Outputs then differ from unbatched (one-row) evaluation only in float rounding, so a season run
this way records ``inference: padded-16`` in its manifest and is never mixed with an unbatched run of the same
output directory.
"""
from __future__ import annotations

import threading
from collections import Counter
from contextlib import contextmanager

import numpy as np

MIN_ROWS = 16
MODE = f"padded-{MIN_ROWS}"

_active = None  # the process's Batcher, when batching is on


def enable():
    """Turn batching on for this process (Arena worker initialiser); returns the Batcher."""
    global _active
    _active = Batcher()
    return _active


def active():
    return _active


def _pad(parts, rows):
    """Concatenate (obs, legal, path) parts and pad to ``rows`` rows; padding rows are all-legal and copy the last
    path input, so they stay finite. Path inputs are arrays (path features) or lists (raw path tuples)."""
    obs = np.concatenate([p[0] for p in parts])
    legal = np.concatenate([p[1] for p in parts])
    paths = [p[2] for p in parts]
    extra = rows - len(obs)
    if extra > 0:
        obs = np.concatenate([obs, np.zeros((extra, *obs.shape[1:]), dtype=obs.dtype)])
        legal = np.concatenate([legal, np.ones((extra, *legal.shape[1:]), dtype=legal.dtype)])
    if paths[0] is None:
        path = None
    elif isinstance(paths[0], np.ndarray):
        path = np.concatenate(paths)
        if extra > 0:
            path = np.concatenate([path, np.repeat(path[-1:], extra, axis=0)])
    else:
        path = [r for p in paths for r in p]
        path += [path[-1]] * max(extra, 0)
    return obs, legal, path


def evaluate_padded(evaluator, parts, rows=None):
    """One forward pass over the concatenated parts, padded to at least ``MIN_ROWS`` rows; per-part results."""
    counts = [len(p[0]) for p in parts]
    total = sum(counts)
    rows = max(rows or 0, MIN_ROWS, total)
    probs, values = evaluator.evaluate(lambda: _pad(parts, rows), rows)
    values = np.asarray(values)
    out, start = [], 0
    for n in counts:
        out.append((probs[start:start + n], values[start:start + n]))
        start += n
    return out


class _Request:
    __slots__ = ("inputs", "count", "result", "error", "done")

    def __init__(self, inputs, count):
        self.inputs, self.count, self.result, self.error, self.done = inputs, count, None, None, False


class Batcher:
    def __init__(self):
        self._cv = threading.Condition()
        self._running = 0
        self._pending = {}  # id(evaluator) -> (evaluator, [requests])
        self._checked = set()
        self.stats = Counter()

    @contextmanager
    def participant(self):
        """A game thread: while inside, its requests are waited for before a pass runs."""
        with self._cv:
            self._running += 1
        try:
            yield
        finally:
            with self._cv:
                self._running -= 1
                self._flush_if_idle()

    def evaluate(self, evaluator, inputs, count):
        request = _Request(inputs, count)
        with self._cv:
            if self._running <= 0:
                raise RuntimeError("Batched evaluation outside a participating game thread")
            self._pending.setdefault(id(evaluator), (evaluator, []))[1].append(request)
            self._running -= 1
            self._flush_if_idle()
            while not request.done:
                self._cv.wait()
            # counted as running again by the pass that answered it (see _flush_if_idle)
        if request.error is not None:
            raise request.error
        return request.result

    def _flush_if_idle(self):
        if self._running > 0 or not self._pending:
            return
        pending, self._pending = self._pending, {}
        for evaluator, requests in pending.values():
            try:
                parts = [r.inputs() for r in requests]
                if id(evaluator) not in self._checked:
                    self._check(evaluator, parts)
                    self._checked.add(id(evaluator))
                for request, result in zip(requests, evaluate_padded(evaluator, parts)):
                    request.result = result
                self.stats.update(passes=1, rows=sum(r.count for r in requests), requests=len(requests))
            except Exception as exc:  # every waiting game gets the error (the Arena records an agent error)
                for request in requests:
                    request.error = exc
            for request in requests:
                request.done = True
            # The answered games run again from now on, before they wake: otherwise the first one to wake would
            # find nobody else running and send its next request alone.
            self._running += len(requests)
        self._cv.notify_all()

    @staticmethod
    def _check(evaluator, parts):
        """The first rows must come out the same alone (padded) and among other rows in a four times larger pass."""
        probe = [tuple(x[:1] if x is not None else None for x in parts[0])]
        filler = [tuple(x[:1] if x is not None else None for x in p) for p in parts] * (4 * MIN_ROWS)
        alone = evaluate_padded(evaluator, probe)[0]
        mixed = evaluate_padded(evaluator, probe + filler, rows=4 * MIN_ROWS + 1)[0]
        if not (np.array_equal(alone[0], mixed[0]) and np.array_equal(alone[1], mixed[1])):
            raise RuntimeError(f"Network outputs depend on the batch at {MIN_ROWS}+ rows on this machine; "
                               "batched Arena evaluation is not reproducible here")


class BatchedEvaluator:
    """An evaluator for the Rust search whose ``evaluate`` goes through the process Batcher. ``stats`` counts this
    thread's requests (as ``forward_batches``), so per-decision statistics stay per game."""

    def __init__(self, evaluator, batcher):
        self._inner, self._batcher, self._local = evaluator, batcher, threading.local()

    def __getattr__(self, name):  # network, needs_path, path_input, ...
        return getattr(self._inner, name)

    @property
    def stats(self):
        if not hasattr(self._local, "stats"):
            self._local.stats = Counter()
        return self._local.stats

    def evaluate(self, inputs, count):
        self.stats.update(forward_batches=1, model_evaluations=count)
        return self._batcher.evaluate(self._inner, inputs, count)

    def __call__(self, nodes):
        raise RuntimeError("Batched evaluation needs the Rust search backend")
