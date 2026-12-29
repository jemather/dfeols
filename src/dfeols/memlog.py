"""A worker's memory, said in its own log (stderr: the batch job's .err file) as it runs.

Dask's own lines say a worker was paused, spilled or killed, not how it got there: Kilts
37306740's workers were killed past 95% too fast for the nanny to say why, and 37315824's
stalled minutes with no sign of what they held. MemoryLog, a worker plugin, starts a thread
in each worker process (a thread, not a callback on the event loop, so it still writes while a
task or a spill holds the loop) that writes a line every `every` seconds, and at once when the
process grows by `jump` of its limit since the last line:

    2026-12-29 06:10:00 dfeols memory: rss 21.3 GB (61%), at most 24.1 since the last line,
    26.0 ever, of 35.0 GB; dask holds
    4.2 GB in 2 results, 0 spilled; CG cache 0.9 GB; node 40.2 GB free; running
    dfeols-r1-...-1234 for 312 s; event loop last ran 0 s ago

DFEOLS_MEMORY_LOG_S sets `every` in the worker's environment (cluster job scripts set it);
0 or unset turns the thread off, so a LocalCluster's workers stay quiet unless asked.
"""

from __future__ import annotations

import os
import sys
import threading
import time

ENV = "DFEOLS_MEMORY_LOG_S"
DEFAULT_S = 60.0  # what cluster job scripts set
SAMPLE_S = 5.0  # how often the process is measured between lines
JUMP = 0.10  # a line at once when rss grows by this share of the limit since the last one

try:  # a plain base when distributed is missing (the plugin is only used with it)
    from distributed.diagnostics.plugin import WorkerPlugin as _Base
except Exception:  # pragma: no cover
    _Base = object


def _gb(b) -> str:
    return f"{b / 1e9:.1f}"


def line(worker, seen: dict, loop_ago: float | None, top: int = 0) -> str:
    """One memory line for `worker` (a distributed.Worker). seen maps a running key to when
    this thread first saw it; keys no longer running are dropped from it. top: the highest
    rss sampled since the last line."""
    import psutil

    p = psutil.Process()
    rss = p.memory_info().rss
    limit = getattr(getattr(worker, "memory_manager", None), "memory_limit", None) or 0
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # KB on Linux
    except Exception:
        peak = rss
    top = max(top, rss)
    parts = [f"rss {_gb(rss)} GB" + (f" ({100 * rss / limit:.0f}%)" if limit else "")
             + f", at most {_gb(top)} since the last line, {_gb(peak)} ever"
             + (f", of {_gb(limit)} GB" if limit else "")]
    try:
        st = worker.state
        fast = getattr(worker.data, "fast", None)
        slow = getattr(worker.data, "slow", None)
        n_slow = len(slow) if slow is not None else 0
        in_mem = list((fast if fast is not None else worker.data).keys())
        # WorkerState.nbytes is one total (an int); a result's size is on its TaskState. Read
        # as a dict it raised whenever the worker held anything, and the except below dropped
        # this part from the line (Kilts 37319504: missing from 98% of the lines)
        nb = sum(int(getattr(st.tasks.get(k), "nbytes", 0) or 0) for k in in_mem)
        parts.append(f"dask holds {_gb(nb)} GB in {len(in_mem)} results, {n_slow} spilled")
    except Exception:
        pass
    try:
        from .worker import iter_cache_in_use

        parts.append(f"CG cache {_gb(iter_cache_in_use())} GB")
    except Exception:
        pass
    try:
        parts.append(f"node {_gb(psutil.virtual_memory().available)} GB free")
    except Exception:
        pass
    now = time.monotonic()
    try:
        keys = [str(ts.key) for ts in list(worker.state.executing)]
    except Exception:
        keys = []
    for k in list(seen):
        if k not in keys:
            del seen[k]
    for k in keys:
        seen.setdefault(k, now)
    parts.append("running " + (", ".join(f"{k} for {now - seen[k]:.0f} s" for k in keys) or "nothing"))
    if loop_ago is not None:
        parts.append(f"event loop last ran {loop_ago:.0f} s ago")
    return f"{time.strftime('%Y-%m-%d %H:%M:%S')} dfeols memory: " + "; ".join(parts)


class MemoryLog(_Base):
    """Worker plugin: a thread writing `line` to stderr (see the module docstring)."""

    name = "dfeols-memory-log"

    def __init__(self, every: float | None = None, sample: float = SAMPLE_S, jump: float = JUMP):
        self.every, self.sample, self.jump = every, sample, jump

    def setup(self, worker):
        every = self.every
        if every is None:
            try:
                every = float(os.environ.get(ENV, "0") or 0)
            except ValueError:
                every = 0.0
        self._stop = threading.Event()
        if every <= 0:
            return
        self._thread = threading.Thread(target=self._run, args=(worker, every), daemon=True,
                                        name="dfeols-memory-log")
        self._thread.start()

    def teardown(self, worker):
        stop = getattr(self, "_stop", None)
        if stop is not None:
            stop.set()

    def _run(self, worker, every: float) -> None:
        import psutil

        beat = {"t": time.monotonic()}

        def tick():
            beat["t"] = time.monotonic()

        limit = getattr(getattr(worker, "memory_manager", None), "memory_limit", None) or 0
        seen: dict = {}
        last_t, last_rss, top = 0.0, 0, 0
        while not self._stop.wait(min(self.sample, every)):
            try:
                loop = getattr(worker, "loop", None)
                if loop is not None:
                    loop.add_callback(tick)
                now = time.monotonic()
                rss = psutil.Process().memory_info().rss
                top = max(top, rss)
                grew = limit and rss - last_rss >= self.jump * limit
                if now - last_t >= every or grew:
                    print(line(worker, seen, max(0.0, now - beat["t"] - self.sample), top),
                          file=sys.stderr, flush=True)
                    last_t, last_rss, top = now, rss, 0
            except Exception:  # a log line is never worth a worker
                pass


def register(client) -> None:
    """Register MemoryLog with `client`'s cluster: its workers now and those that join later.
    Quietly does nothing for a client without plugins (a test's stand-in)."""
    reg = getattr(client, "register_plugin", None)
    if reg is None:
        return
    try:
        reg(MemoryLog(), name=MemoryLog.name)
    except Exception:
        pass
