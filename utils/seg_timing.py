"""Opt-in Seg stage timings, excluding time spent waiting for user input."""

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import sys
from functools import wraps
from time import perf_counter


_active = ContextVar('seg_timings', default=None)


class SegTimings:
    def __init__(self, *, verbose=True, stats=None):
        self.verbose, self.output = verbose, stats
        self.records = defaultdict(lambda: dict(calls=0, seconds=0., self_seconds=0.))
        self.frames = []
        self.input_seconds = 0.

    def __enter__(self):
        self.token = _active.set(self)
        self.start = perf_counter()
        return self

    def __exit__(self, kind, value, traceback):
        elapsed = perf_counter()-self.start
        self.stats = dict(wall_seconds=elapsed, input_seconds=self.input_seconds,
                          compute_seconds=elapsed-self.input_seconds,
                          stages=dict(self.records), status='ok' if kind is None else 'error')
        if self.output is not None:
            self.output.update(self.stats)
        _active.reset(self.token)
        if self.verbose:
            print(f"[SEG-TIME] compute={self.stats['compute_seconds']:.4f}s; "
                  f"input={self.input_seconds:.4f}s; wall={elapsed:.4f}s")
            for name, record in sorted(self.records.items(), key=lambda item: -item[1]['self_seconds']):
                print(f"[SEG-TIME] {name}: calls={record['calls']}; "
                      f"total={record['seconds']:.4f}s; self={record['self_seconds']:.4f}s")

    @contextmanager
    def measure(self, name):
        frame = dict(start=perf_counter(), input=self.input_seconds, children=0.)
        self.frames.append(frame)
        try:
            yield
        finally:
            seconds = perf_counter()-frame['start']-(self.input_seconds-frame['input'])
            self.frames.pop()
            record = self.records[name]
            record['calls'] += 1
            record['seconds'] += seconds
            record['self_seconds'] += max(0., seconds-frame['children'])
            if self.frames:
                self.frames[-1]['children'] += seconds


def timed(name):
    def decorate(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            timings = _active.get()
            if timings is None:
                return function(*args, **kwargs)
            with timings.measure(name):
                return function(*args, **kwargs)
        return wrapper
    return decorate


def timed_pipeline(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if _active.get() is not None:
            with stage('pipeline'):
                return function(*args, **kwargs)
        with SegTimings(verbose=kwargs.get('verbose', True), stats=kwargs.get('timing_stats')):
            with stage('pipeline'):
                return function(*args, **kwargs)
    return wrapper


def read_answer(input_fn, prompt):
    start = perf_counter()
    try:
        sys.stdout.flush()
        return input_fn(prompt)
    finally:
        timings = _active.get()
        if timings is not None:
            timings.input_seconds += perf_counter()-start


def compute_time():
    timings = _active.get()
    return perf_counter()-(timings.input_seconds if timings is not None else 0.)


def stage(name):
    timings = _active.get()
    return timings.measure(name) if timings is not None else nullcontext()
