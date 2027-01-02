# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Scheduler-agnostic execution: build a Dask executor, or a coordinator job
script, from a site profile (see dfeols.site).

    ex = dfeols.executor("mycluster")             # elastic workers via the scheduler
    ex = dfeols.executor("local", max_workers=8)  # this machine
    res = dfeols.fit(ds, "y ~ x | unit + time", cluster="unit", executor=ex)

Supported schedulers: Slurm, PBS/Torque, SGE/UGE, LSF (all through
dask-jobqueue) and local. Slurm is tested on a real cluster; the others use
dask-jobqueue's job templates and need a site check (`dfeols jobscript`).

Site-specific workarounds live here, not in user code:
  * Slurm: a /proc SLURM_CONF inside a job breaks nested sbatch (configless
    sites) -> cleared before submitting worker jobs.
  * All: the coordinator listens on a private (cluster-internal) interface,
    since a campus/public address is often unreachable from compute nodes.
  * interface = "ib": the coordinator and every worker use their own node's InfiniBand
    (IPoIB) address. OSCER's nodes default to Ethernet (eno1) and dfeols' traffic went over
    it: D6 r4's CG steps copied a 0.76 GB block to every worker and summed parts of that
    size, and waited 50-110 s a step before any task ran. IB names differ by node type
    (ibp4s0, ib0), so each job finds its own at start.
"""

from __future__ import annotations

import ipaddress
import logging
import math
import os
import re
import shlex
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .lock import _job_id
from .site import Profile
from .site import profile as load_profile

log = logging.getLogger("dfeols")
# the pool's routine notes (queue waits, keep times, IO ceiling, addresses): to pool.log in the
# job's log folder, not the main log (Ted 2026-12-22: one design for every fit, less prose).
# Warnings stay on the main log. With no log folder (local runs) the notes are dropped.
pool_log = logging.getLogger("dfeols.pool")
pool_log.propagate = False
pool_log.setLevel(logging.INFO)
pool_log.addHandler(logging.NullHandler())


def attach_pool_log(log_dir) -> Path | None:
    """Send pool_log to <log_dir>/pool.log (idempotent)."""
    if not log_dir:
        return None
    path = (Path(log_dir) / "pool.log").resolve()
    if not any(getattr(h, "baseFilename", None) == str(path) for h in pool_log.handlers):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            h = logging.FileHandler(path)
        except OSError as e:
            log.warning("cluster: no pool log (%s)", e)
            return None
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        pool_log.addHandler(h)
    return path
QUEUE_NOTE_S = 1800.0  # the 'worker has waited N min in the queue' line, at most this often

THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "POLARS_MAX_THREADS",
)
TASK_THREAD_VARS = {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"}


# --------------------------------------------------------------- utilities
def walltime_seconds(s: str, scheduler: str = "slurm") -> int:
    """Walltime string to seconds. Accepts D-HH:MM:SS, HH:MM:SS, and for LSF
    HH:MM (LSF's -W format); for others MM:SS with two fields."""
    s = str(s).strip()
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = [int(p) for p in s.split(":")]
    if len(parts) == 2 and scheduler == "lsf":
        parts = parts + [0]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts
    return days * 86400 + h * 3600 + m * 60 + sec


def native_walltime(s: str, scheduler: str) -> str:
    """Convert a walltime in any accepted form to the scheduler's own format:
    Slurm D-HH:MM:SS, PBS/SGE HHH:MM:SS (hours may exceed 24), LSF HHH:MM."""
    secs = walltime_seconds(s, scheduler)
    h, rem = divmod(secs, 3600)
    m, sec = divmod(rem, 60)
    if scheduler == "slurm":
        d, h = divmod(h, 24)
        return (f"{d}-" if d else "") + f"{h:02d}:{m:02d}:{sec:02d}"
    if scheduler == "lsf":
        return f"{h:02d}:{m:02d}"
    return f"{h:02d}:{m:02d}:{sec:02d}"


def private_interface() -> str | None:
    """A network interface with a private IPv4 address, preferring 10.x."""
    import psutil

    best = []
    stats = psutil.net_if_stats()
    for name, addrs in psutil.net_if_addrs().items():
        st = stats.get(name)
        if st is not None and not st.isup:
            continue
        for a in addrs:
            if a.family != socket.AF_INET:
                continue
            ip = ipaddress.ip_address(a.address)
            if ip.is_loopback or ip.is_link_local or not ip.is_private:
                continue
            best.append((0 if a.address.startswith("10.") else 1, name, a.address))
    return sorted(best)[0][1] if best else None


def ib_interface() -> str | None:
    """The first InfiniBand (IPoIB) interface that is up and has an IPv4 address: a name
    starting with "ib" (ib0, ibp4s0, ...)."""
    import psutil

    stats = psutil.net_if_stats()
    for name in sorted(psutil.net_if_addrs()):
        st = stats.get(name)
        if name.startswith("ib") and (st is None or st.isup) and _interface_ips(name):
            return name
    return None


# worker job prologue for interface = "ib": the node's own IPoIB address, else its primary
# address (said in the worker's log); the worker listens there (--host)
IB_HOST_LINES = [
    "DFEOLS_WORKER_HOST=$(ip -br -4 addr 2>/dev/null | awk '$1 ~ /^ib/ && $2 == \"UP\" "
    "{ sub(\"/.*\", \"\", $3); print $3; exit }')",
    'if [ -z "$DFEOLS_WORKER_HOST" ]; then DFEOLS_WORKER_HOST=$(hostname -I | awk \'{print $1}\'); '
    'echo "dfeols: no InfiniBand address on $(hostname); worker listens on $DFEOLS_WORKER_HOST" >&2; fi',
    "export DFEOLS_WORKER_HOST",
]


def _interface_ips(name: str) -> list[str]:
    import psutil

    return [a.address for a in psutil.net_if_addrs().get(name, []) if a.family == socket.AF_INET]


def fix_scheduler_env(scheduler: str) -> None:
    if scheduler == "slurm":
        conf = os.environ.get("SLURM_CONF", "")
        if conf.startswith("/proc/"):
            os.environ.pop("SLURM_CONF")
            pool_log.info("cleared SLURM_CONF=%s so sbatch works inside a job", conf)


def _memory_bytes(mem: str) -> int:
    from dask.utils import parse_bytes

    return int(parse_bytes(mem))


def local_worker_env(cores, memory: str) -> dict[str, str]:
    """Environment of a local cluster's worker processes: the thread counts and Polars memory
    budget a batch-system worker gets from _env_lines. Set in each worker (Nanny env), not
    inherited from the coordinator's: on one 256 GB node (36695563) 16 local workers took the job's
    POLARS_MAX_THREADS=64 and the node's RAM as their Polars budget, and D5 price's prep encode
    (one ~32M-row file a task) went over their 15.6 GB in a minute. A Polars partitioned sink
    of 15M rows peaked at 0.5 GB on 4 threads, 2.0 GB on 64 (valiant, 2026-12-13)."""
    env = {v: "1" if v in TASK_THREAD_VARS else str(int(cores)) for v in THREAD_VARS}
    env["POLARS_OVERRIDE_TOTAL_MEMORY_MB"] = str(int(_memory_bytes(memory) * 0.9 / 2**20))
    return env


_spawn_lock = threading.Lock()
_spawn_users = 0
_spawn_saved: dict[str, str | None] = {}


@contextmanager
def _spawn_env(env: dict[str, str]):
    """Hold env in this process's environment while a local worker process spawns, then put the
    coordinator's values back. The Nanny's own `env` is applied inside the worker only after
    spawn has re-imported the coordinator's main script, so a driver that imports Polars at the
    top (bench_dfeols.py) fixed each worker's Polars pool from the job's POLARS_MAX_THREADS:
    37039437 ran 16 local workers on 64 Polars threads each, and D5 price's encode went over
    16 GiB a worker (a 39M-row encode on one worker: 2.7 GB on 4 threads, 10.4 GB on 24).
    Workers of a cluster start concurrently and want the same values, so the variables stay set
    until the last of them has started (counted); the coordinator's Polars, Numba and BLAS have
    read theirs at import, long before."""
    global _spawn_users, _spawn_saved
    with _spawn_lock:
        if _spawn_users == 0:
            _spawn_saved = {k: os.environ.get(k) for k in env}
        _spawn_users += 1
        os.environ.update(env)
    try:
        yield
    finally:
        with _spawn_lock:
            _spawn_users -= 1
            if _spawn_users == 0:
                for k, v in _spawn_saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


_local_nanny_class = None


def _local_nanny():
    """A Nanny that spawns its worker process (first start and every restart) inside
    `_spawn_env` with the env it was given."""
    global _local_nanny_class
    if _local_nanny_class is None:
        from distributed import Nanny

        class LocalNanny(Nanny):
            def __init__(self, *args, env=None, **kwargs):
                self._spawn_vars = {k: str(v) for k, v in (env or {}).items()}
                super().__init__(*args, env=env, **kwargs)

            async def instantiate(self):
                with _spawn_env(self._spawn_vars):
                    return await super().instantiate()

        _local_nanny_class = LocalNanny
    return _local_nanny_class


def _env_lines(p: Profile, cores: int, memory: str | None = None, worker: bool = False) -> list[str]:
    # a worker runs several tasks at once, a thread each: BLAS and OpenMP get one thread per
    # task (no oversubscription); Polars and Rayon share one pool of the job's cores
    lines = [f"export {v}={1 if worker and v in TASK_THREAD_VARS else cores}" for v in THREAD_VARS]
    # Polars sizes its memory budget from the node's RAM, not the job's limit,
    # and spills to /var/tmp, which is small on many compute nodes. Pin both. Polars 2's
    # streaming engine spills to POLARS_OOC_SPILL_DIR (default /var/tmp/polars-$USER/spill)
    # and ignores POLARS_TEMP_DIR, so set both. The spill dir gets a folder per host: Polars
    # keeps each process's spill in <dir>/<pid> and removes the <pid> folders whose process
    # it doesn't see running, which on shared scratch includes every live process on another
    # node (FPP job 36684744: the coordinator's folder vanished and its streaming query
    # panicked 6,592 times per data step).
    if memory:
        lines.append(f"export POLARS_OVERRIDE_TOTAL_MEMORY_MB={int(_memory_bytes(memory) * 0.9 / 2**20)}")
    spill = str(p.scratch_dir("tmp", "polars")) if p.scratch else "${TMPDIR:-/tmp}/polars-$USER"
    host_spill = f"{spill}/spill/$(hostname -s)"
    lines += [f"mkdir -p {host_spill}", f"export POLARS_TEMP_DIR={spill}",
              f"export POLARS_OOC_SPILL_DIR={host_spill}"]
    # Dask logs "Event loop was unresponsive" at INFO whenever a task holds the GIL over 3 s,
    # which on OSCER was 95% of a worker's .err (cellxgene H:L2, 36372921: 6521 messages, 26
    # over 30 s). Report only stalls long enough to matter; a profile's env can lower it.
    lines.append("export DASK_DISTRIBUTED__ADMIN__TICK__LIMIT=30s")
    if worker:
        # No spilling of results to disk. Dask spills past 70% of a worker's memory (and to
        # 60% of it), pickling each result and writing it on the worker's event loop, with a
        # gc.collect(): a shard's round-1 result is GBs, and dfeols sizes tasks to Dask's
        # pause point (80%), so a 32 GB worker past 22.4 GB spilled during or after every
        # large task. Kilts 37315824 (32 GB): event loop unresponsive p50 65 s, max 487 s,
        # heartbeats missed, 157 workers closed by their nanny. Results are fetched as soon
        # as they are done; a worker short of memory pauses instead (and a profile's env
        # can turn spilling back on)
        lines += ["export DASK_DISTRIBUTED__WORKER__MEMORY__TARGET=False",
                  "export DASK_DISTRIBUTED__WORKER__MEMORY__SPILL=False"]
        # a line of the worker's memory every minute in its .err (dfeols.memlog)
        lines.append("export DFEOLS_MEMORY_LOG_S=60")
    lines += [f"export {k}={shlex.quote(str(v))}" for k, v in p.env.items()]
    return lines


# ------------------------------------------------- per-scheduler job kwargs
def _job_kwargs(p: Profile, cores: int, memory: str, walltime: str, *, worker: bool) -> dict:
    """dask-jobqueue keyword arguments that book `cores` CPUs and `memory` for one job: a
    worker gets a Dask thread per core (tasks ask for memory; see DaskExecutor), the
    coordinator job one."""
    s = p.scheduler
    kw = dict(
        cores=cores if worker else 1,
        processes=1,
        memory=memory,
        walltime=native_walltime(walltime, s),
        queue=p.queue,
        job_extra_directives=list(p.extra_directives),
    )
    if s in ("slurm", "pbs") and p.account:
        kw["account"] = p.account
    if p.project and s in ("pbs", "sge", "lsf"):
        kw["project"] = p.project
    if s == "slurm":
        kw["job_cpu"] = cores
    elif s == "pbs":
        spec = p.worker.get("resource_spec") or "select=1:ncpus={cores}:mem={memory}"
        kw["resource_spec"] = spec.format(cores=cores, memory=memory)
    elif s == "sge":
        pe = p.worker.get("pe", "smp")
        per_slot = max(_memory_bytes(memory) // max(cores, 1) // 2**20, 1)
        spec = p.worker.get("resource_spec") or "h_vmem={per_slot}M"
        kw["resource_spec"] = spec.format(cores=cores, memory=memory, per_slot=per_slot)
        kw["job_extra_directives"] = kw["job_extra_directives"] + [f"-pe {pe} {cores}"]
    elif s == "lsf":
        kw["ncpus"] = cores
        kw["mem"] = _memory_bytes(memory)
        if p.worker.get("lsf_units"):
            kw["lsf_units"] = p.worker["lsf_units"]
    return kw


_CLASSES = {"slurm": "SLURMCluster", "pbs": "PBSCluster", "sge": "SGECluster", "lsf": "LSFCluster"}
_JOBS = {
    "slurm": ("dask_jobqueue.slurm", "SLURMJob"),
    "pbs": ("dask_jobqueue.pbs", "PBSJob"),
    "sge": ("dask_jobqueue.sge", "SGEJob"),
    "lsf": ("dask_jobqueue.lsf", "LSFJob"),
}


# ------------------------------------------------------------- executors
def worker_log_tag() -> str:
    """Folder name for this coordinator's worker logs under <scratch>/logs/.

    The coordinator's own job id, so a run's worker logs (each named by the
    worker's job id) sit together and can be found from the parent job.
    Outside a batch job: local-<YYYYmmdd-HHMMSS>-<pid>.
    """
    jid = _job_id()
    if jid:
        return jid.replace("/", "_")
    return f"local-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"


def worker_job_name() -> str:
    """Scheduler job name for this coordinator's worker jobs: `<coordinator job name>-worker`,
    so `squeue`, `sacct` and the worker log files (`<name>-<worker job id>.out/.err` on SLURM)
    show which run each worker belongs to. `dfeols-worker` outside a batch job, or when the
    scheduler gives no name. Characters outside [A-Za-z0-9._-] become `_`."""
    for k in ("SLURM_JOB_NAME", "PBS_JOBNAME", "JOB_NAME", "LSB_JOBNAME"):
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", os.environ.get(k, "")).strip("_")
        if name and _job_id():
            return name if name.endswith("-worker") else f"{name}-worker"
    return "dfeols-worker"


def retire_spread_seconds(life: float, minutes: float | None = None,
                          fraction: float | None = None) -> int:
    """Half-width of the window workers retire in (Dask's --lifetime-stagger): `minutes` if
    given; else `fraction` / 2 of the lifetime, so lifetimes are drawn over the last `fraction`
    of it (0.4: 60-100%); else 10% of the lifetime (80-100%), at least 5 min. Never more than a
    quarter of it (50-100%).

    A wide window breaks up a batch of workers that started together: Kilts 37443764
    (2027-01-01) lost its first batch at once, ~104 workers to 49, at a 4 h walltime while
    replacements waited 3-4.5 h. Each worker's own end is what replace-ahead and retire_at_pass
    plan by (`retiring`'s ends, `due_to_retire`), so they follow any spread."""
    if minutes is not None:
        s = 60 * float(minutes)
    elif fraction is not None:
        s = float(fraction) * life / 2
    else:
        s = max(0.1 * life, 300)
    return int(min(max(s, 0), life / 4))


def allowed_failures(max_workers: int, n: int | None = None) -> int:
    """Dask's allowed-failures: a task fails (KilledWorker) once it has been on this many + 1
    workers that left while running it. `n` if given, else half of max_workers, so a task
    fails when it has outlived half the pool plus one; never below Dask's default 3."""
    if n is not None:
        return int(n)
    return max(int(0.5 * max_workers), 3)


def make_cluster(p: Profile, log_directory: str | None = None):
    """Create (not scale) a Dask cluster for profile p."""
    w = p.worker
    if p.scheduler == "local":
        from distributed import LocalCluster

        return LocalCluster(
            n_workers=0,
            threads_per_worker=int(w["cores"]),
            processes=True,
            worker_class=_local_nanny(),
            dashboard_address=None,
            resources={"MEMORY": _memory_bytes(w["memory"])},
            env=local_worker_env(w["cores"], w["memory"]),
        )

    import dask_jobqueue

    fix_scheduler_env(p.scheduler)
    kw = _job_kwargs(p, w["cores"], w["memory"], w["walltime"], worker=True)
    ib = p.interface == "ib"
    if p.interface:
        if ib:
            name = ib_interface()
            if name is None:
                # Workers on IB addresses are unreachable from a coordinator without IB (seen on
                # OSCER: the scheduler could not gather results), so all stay on Ethernet.
                name = private_interface()
                ib = False
                log.warning("cluster: interface = \"ib\" but this node has no InfiniBand address; "
                            "the coordinator listens on %s and workers stay on their default "
                            "addresses (Ethernet)", name)
        else:
            name = private_interface() if p.interface == "auto" else p.interface
        if name:
            pool_log.info("coordinator listens on %s (%s)", name, ", ".join(_interface_ips(name)))
            kw.setdefault("scheduler_options", {})["interface"] = name
    wall = walltime_seconds(w["walltime"], p.scheduler)
    life = max(wall - min(60 * int(w["retire_minutes"]), wall // 4), 300)
    # Dask picks each worker's lifetime uniformly in center +/- stagger; the center sits a
    # stagger below `life`, so no worker outlives `life` (the walltime margin), and workers
    # that started together retire over a 2 x stagger window instead of all at once
    stagger = retire_spread_seconds(life, w.get("retire_spread_minutes"), w.get("retire_spread_fraction"))
    center = life - stagger
    pool_log.info("worker lifetimes drawn from %.0f to %.0f min of a %.0f min walltime",
                  (center - stagger) / 60, life / 60, wall / 60)
    # tasks on a worker that leaves count against it; planned retirements and slow
    # connections are not the task's fault (OSCER H L2, 2026-11-20: KilledWorker after 4)
    kw.setdefault("scheduler_options", {})["allowed_failures"] = allowed_failures(
        w["max_workers"], w.get("allowed_failures"))
    if log_directory or p.scratch:
        ld = Path(log_directory) if log_directory else p.scratch_dir("logs", worker_log_tag())
        ld.mkdir(parents=True, exist_ok=True)
        kw["log_directory"] = str(ld)
        attach_pool_log(ld)
        pool_log.info("worker logs in %s", ld)
    kw["death_timeout"] = max(int(60 * float(w.get("start_minutes", 10))), 60)
    cls = getattr(dask_jobqueue, _CLASSES[p.scheduler])
    cl = cls(
        job_name=worker_job_name(),
        local_directory=w.get("local_directory") or "${TMPDIR:-/tmp}",
        job_script_prologue=list(p.prologue)
        + _env_lines(p, w["cores"], w["memory"], worker=True)
        + (IB_HOST_LINES if ib else []),
        worker_extra_args=(["--host", "$DFEOLS_WORKER_HOST"] if ib else [])
        + [
            "--lifetime",
            f"{center}s",
            "--lifetime-stagger",
            f"{stagger}s",
            "--resources",
            f"MEMORY={_memory_bytes(w['memory'])}",
        ],
        **kw,
    )
    cl.dfeols_log_directory = kw.get("log_directory")  # diag.attach_scheduler_log: next to them
    cl.dfeols_lifetime = (center, stagger)  # seconds, and the --lifetime-stagger either side
    return cl


def executor(
    profile: str | Profile | None = None,
    *,
    tick: float = 10.0,
    log_directory: str | None = None,
    hold: bool = False,
    **overrides,
):
    """Return a DaskExecutor whose workers come from the profile's scheduler.

    Workers join as the scheduler starts them. The Dask client and cluster are available as
    `ex.client` and `ex.cluster`.

    Parameters
    ----------
    profile : str or Profile, optional
        Site profile (see `dfeols.profile`). Default `$DFEOLS_PROFILE`, else the config's
        default, else `"local"`.
    tick : float, default 10.0
        Seconds between the coordinator's scheduler queries while tasks run.
    log_directory : str, optional
        Folder for the worker jobs' logs. Default `<scratch>/logs/...` when the profile has
        a scratch directory.
    hold : bool, default False
        Ask for `max_workers` and keep them while idle (sessions), instead of adapting
        between `min_workers` and `max_workers`.
    **overrides
        Worker settings (`cores`, `memory`, `walltime`, `max_workers`, `min_workers`,
        `retire_minutes`) and profile keys (`queue`, `account`, ...) for this executor only.

    Returns
    -------
    DaskExecutor
    """
    from distributed import Client

    from .executors import DaskExecutor

    if isinstance(profile, Profile):
        p = profile.with_overrides(**overrides)
    else:
        p = load_profile(profile, **overrides)
    cl = make_cluster(p, log_directory)
    w = p.worker
    if p.scheduler == "local" or hold:
        cl.scale(w["max_workers"])
    else:
        # Scale up fast, scale down slowly. Dask's default releases a worker
        # after ~3 s idle, which throws away workers that waited minutes in the
        # queue whenever there is a pause (between rounds, between fits, while
        # the coordinator solves). Release only after `idle_minutes` idle.
        interval = 10.0
        wait = max(int(60 * float(w.get("idle_minutes", 15)) / interval), 1)
        cl.adapt(
            minimum_jobs=w["min_workers"],
            maximum_jobs=w["max_workers"],
            interval=f"{interval}s",
            wait_count=wait,
        )
        # innermost, so replace-ahead and the IO ceiling see the held target as adapt's own
        _pool_hold(cl)
        if w.get("replace_ahead", True):
            _replace_ahead(cl, w["max_workers"], 60 * float(w.get("queue_wait_minutes", 30)),
                           max_spares=w.get("replace_ahead_max"),
                           quick_wait=60 * float(w.get("quick_wait_minutes", 3)),
                           lead_cap=float(w.get("replace_ahead_lead_cap", 0.75)))
        if w.get("io_ceiling", True):
            _pool_ceiling(cl, w)
        if w.get("keep_with_queue", True):
            _pool_keep(cl, interval, floor=60 * float(w.get("idle_minutes", 15)),
                       cap=60 * float(w.get("keep_cap_minutes", 60)),
                       prior_wait=60 * float(w.get("queue_wait_minutes", 30)))
    client = Client(cl)
    if p.scheduler == "slurm":
        _replace_lost_jobs(cl, w["max_workers"])
    if p.scheduler != "local":
        _restart_guard(cl, int(w.get("restart_limit", 3)), 60 * float(w.get("restart_window_minutes", 30)),
                       node_of=_slurm_node if p.scheduler == "slurm" else None,
                       max_excluded=max(3, w["max_workers"] // 4))
    if p.scheduler != "local" or log_directory:
        from .diag import attach_scheduler_log

        attach_scheduler_log(getattr(cl, "dfeols_log_directory", None) or log_directory)
    ex = DaskExecutor(
        client, max_workers=w["max_workers"], tick=tick, worker_memory=_memory_bytes(w["memory"]),
        retire_at_pass=p.scheduler != "local" and bool(w.get("retire_at_pass", True)),
    )
    ex.cluster = cl
    if p.scheduler != "local":
        _close_on_exit(cl)
    ex.profile = p
    logs = getattr(cl, "dfeols_log_directory", None) or log_directory
    # the cluster's one line in the main log; addresses and pool notes are in pool.log there
    log.info(
        "cluster: %s (%s), up to %d workers x %s cores, %s, walltime %s%s",
        p.name, p.scheduler, w["max_workers"], w["cores"], w["memory"], w["walltime"],
        f"; logs in {logs}" if logs else "",
    )  # fmt: skip
    return ex


def _slurm_live_jobs() -> set[str] | None:
    """Job ids of this user's jobs Slurm still has (queued or running); None if squeue fails."""
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    try:
        r = subprocess.run(["squeue", "-h", "-u", user, "-o", "%i"], capture_output=True, text=True, timeout=60)
    except Exception:  # noqa: BLE001
        return None
    if r.returncode:
        return None
    return {x.strip() for x in r.stdout.split() if x.strip()}


def lost_jobs(jobs: dict, connected: set, live: set) -> set:
    """Names of worker jobs that never connected and that the batch system no longer has.

    `jobs` maps a cluster's worker names to their batch job ids, `connected` holds the worker
    names the scheduler has seen, `live` the batch system's job ids. dask-jobqueue counts such a
    job as pending forever (it only drops workers that connected and then left), so adaptive
    scaling never replaces it."""
    return {n for n, j in jobs.items() if j and n not in connected and str(j) not in live}


def _replace_lost_jobs(cl, max_workers: int, every: float = 60.0, live_jobs=_slurm_live_jobs) -> None:
    """Every `every` s, drop worker jobs that ended without connecting (seen gone twice in a
    row), so the cluster submits replacements. Stops replacing, and says so, after
    3 x max_workers losses with no worker ever connected (a broken worker environment)."""
    import asyncio

    from tornado.ioloop import PeriodicCallback

    st = {"suspect": set(), "lost": 0, "ever": False, "stopped": False, "busy": False}

    async def check():
        if st["stopped"] or st["busy"] or cl.status.name in ("closing", "closed"):
            return
        st["busy"] = True
        try:
            seen = {d.get("name") for d in cl.scheduler_info.get("workers", {}).values()}
            st["ever"] = st["ever"] or bool(seen)
            jobs = {n: getattr(j, "job_id", None) for n, j in list(cl.workers.items())}
            cand = {n: j for n, j in jobs.items() if j and n not in seen}
            if not cand:
                st["suspect"] = set()
                return
            live = await asyncio.get_running_loop().run_in_executor(None, live_jobs)
            if live is None:
                return
            gone = lost_jobs(cand, seen, live)
            drop, st["suspect"] = gone & st["suspect"], gone - st["suspect"]
            if not drop:
                return
            for n in sorted(drop):
                log.warning("cluster: worker job %s ended without reaching the scheduler (see its log); "
                            "asking for a replacement", jobs[n])
                cl.workers.pop(n, None)
            st["lost"] += len(drop)
            if not st["ever"] and st["lost"] >= 3 * max_workers:
                st["stopped"] = True
                log.error("cluster: %d worker jobs ended without reaching the scheduler and none ever "
                          "has; not replacing more (check the worker logs)", st["lost"])
                return
            await cl._correct_state()
        except Exception as e:  # noqa: BLE001 (a watcher must not take the cluster down)
            log.warning("cluster: checking for lost worker jobs failed: %r", e)
        finally:
            st["busy"] = False

    pc = PeriodicCallback(check, every * 1000)
    cl.loop.add_callback(pc.start)
    cl.dfeols_lost_jobs = st
    cl.dfeols_lost_jobs_check = check


def _slurm_node(job_id: str) -> str | None:
    """The node a Slurm job runs (or ran) on; None if neither squeue nor sacct says."""
    for cmd in (["squeue", "-h", "-j", str(job_id), "-o", "%N"],
                ["sacct", "-n", "-X", "-P", "-j", str(job_id), "-o", "NodeList"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except Exception:  # noqa: BLE001
            continue
        node = r.stdout.strip().splitlines()[0].strip() if not r.returncode and r.stdout.strip() else ""
        if node and node not in ("(null)", "None assigned"):
            return node
    return None


def exclude_directives(directives: list[str], nodes) -> list[str]:
    """Slurm job directives with `nodes` added to the node exclusion: an existing `--exclude`
    (or `-x`) directive is widened, else one is added. Other directives are kept as they are."""
    import re

    pat = re.compile(r"^\s*(?:--exclude[= ]|-x\s*=?\s*)\s*(\S+)\s*$")
    out, have = [], []
    for d in directives:
        m = pat.match(d)
        if m:
            have += [n for n in m.group(1).split(",") if n]
        else:
            out.append(d)
    allx = list(dict.fromkeys(have + [n for n in nodes if n]))
    return out + ([f"--exclude={','.join(allx)}"] if allx else [])


def exclude_nodes(cl, nodes) -> None:
    """Keep a dask-jobqueue cluster's later worker jobs off `nodes` (Slurm `--exclude`): the
    cluster's job options are shared by its spec for new workers, so this reaches every job
    submitted after it, and none already submitted."""
    opts = [getattr(cl, "new_spec", {}).get("options")]
    opts += [s.get("options") for s in getattr(cl, "worker_spec", {}).values()]
    for o in {id(o): o for o in opts if isinstance(o, dict)}.values():
        if "job_extra_directives" in o:
            o["job_extra_directives"] = exclude_directives(o["job_extra_directives"] or [], nodes)


def restarts_due(times: list[float], now: float, limit: int, window: float) -> bool:
    """Whether a worker job registered at `times` (its first start, then each restart of its
    Dask process) has restarted `limit` or more times within the last `window` s."""
    return limit > 0 and sum(1 for t in times[1:] if now - t <= window) >= limit


# the nanny's line when it restarts its worker past the memory limit (distributed.nanny.memory)
_MEMORY_KILL = re.compile(rb"exceeded \d+% memory budget")


def nanny_memory_kills(log_dir: str | None, job_id: str | None, tail: int = 4 << 20) -> int:
    """How many times a worker job's own nanny restarted it for memory: its log's lines (the
    last `tail` bytes of ``<log_dir>/*-<job_id>.err``, dask-jobqueue's names). 0 if unknown."""
    if not log_dir or not job_id:
        return 0
    n = 0
    for f in Path(log_dir).glob(f"*-{job_id}.err"):
        try:
            with open(f, "rb") as fh:
                fh.seek(max(f.stat().st_size - tail, 0))
                n += len(_MEMORY_KILL.findall(fh.read()))
        except OSError:
            pass
    return n


def _restart_guard(cl, limit: int = 3, window: float = 1800.0, node_of=_slurm_node,
                   max_excluded: int | None = None, clock=time.time,
                   memory_kills=nanny_memory_kills, settle: float | None = None) -> None:
    """Cancel a worker job whose Dask process keeps getting killed and restarted by its nanny, and,
    on Slurm, keep this fit's later worker jobs off its node.

    OSCER H L3 (36464754, 2026-11-27): the four worker jobs on node c880 were each SIGKILLed
    within a minute of every start, 3, 2, 23 and 288 times over 4.5 h, losing 316 workers' finished
    results. Slurm marked none OUT_OF_MEMORY and no Dask memory warning was logged: OSCER does not
    enforce jobs' memory requests, so another job on the node that used more than it asked for ran
    it out of memory. A worker job counts each registration with the scheduler after its first as
    a restart; at `limit` within `window` s it is cancelled and a new one submitted. At most
    `max_excluded` nodes are excluded (default 3; `executor` passes a quarter of max_workers, at
    least 3), so a problem of the fit's own doesn't exclude the whole cluster.

    A worker its own nanny restarted past the memory limit (the "exceeded 95% memory budget"
    lines in its log, `memory_kills`) is the fit's problem, not the node's: it is logged as that
    and left alone, its node not excluded. ZTF base6 S3 (OSCER 36494466, 2026-11-28): every
    restart was the nanny's, and the guard blamed other jobs and excluded 6 healthy nodes.

    The replacement is submitted only after Dask's own clean-up of the cancelled worker
    (`settle` s after the scheduler drops it; default distributed.deploy.lost-worker-timeout +
    2 s): SpecCluster closes the job under a lost worker's name that long after, if no worker of
    that name has connected, and a replacement still in the queue is exactly that. OSCER probe
    36586407 (2026-12-01): the guard cancelled the job and excluded its node, and the replacement
    it submitted at once was cancelled 15 s later, leaving the pool a worker short. If the name
    still has no job a `settle` later (another caller's resubmission caught the same way), it
    asks again, up to 3 times."""
    import asyncio

    if settle is None:
        import dask
        from dask.utils import parse_timedelta

        settle = float(parse_timedelta(dask.config.get("distributed.deploy.lost-worker-timeout", "15s"))) + 2.0

    from distributed.diagnostics.plugin import SchedulerPlugin

    st = {"starts": {}, "excluded": [], "cancelled": 0, "memory": 0, "tasks": set(), "noted": {}}
    cap = 3 if max_excluded is None else max_excluded

    async def act(name, jid, n):
        try:
            loop = asyncio.get_running_loop()
            logs = getattr(cl, "dfeols_log_directory", None)
            kills = await loop.run_in_executor(None, memory_kills, logs, jid)
            if kills:
                st["memory"] += 1
                log.warning("cluster: worker %s (job %s) restarted %d times in %.0f min by its own nanny, "
                            "past the worker's memory limit (%d memory restarts in its log): this fit needs more "
                            "memory on a worker than it has, not a problem of the node; leaving the job and "
                            "its node alone", name, jid or "-", n, window / 60, kills)
                return
            node = None
            if jid and node_of is not None:
                node = await loop.run_in_executor(None, node_of, jid)
            if node and node not in st["excluded"] and len(st["excluded"]) < cap:
                st["excluded"].append(node)
                exclude_nodes(cl, [node])
                where = f"keeping this fit's new workers off node {node}"
            elif node in st["excluded"]:
                where = f"node {node} is already excluded"
            else:
                where = (f"not excluding node {node}: {len(st['excluded'])} are already" if node
                         else "its node is unknown")
            log.warning("cluster: worker %s (job %s) restarted %d times in %.0f min, its process killed each "
                        "time (on a shared node, usually another job using more memory than it asked for); "
                        "cancelling it and asking for a new one, %s", name, jid or "-", n, window / 60, where)
            job = cl.workers.pop(name, None)
            if job is not None:
                await job.close()
            st["cancelled"] += 1
            if settle:  # the scheduler drops the worker, then Dask's clean-up of its name runs
                t0 = loop.time()
                while loop.time() - t0 < 120 and any(
                        d.get("name") == name for d in (getattr(cl, "scheduler_info", None) or {}).get("workers", {}).values()):
                    await asyncio.sleep(1)
                await asyncio.sleep(settle)
            for k in range(3):
                await cl._correct_state()
                if not settle:
                    break
                await asyncio.sleep(settle)
                if cl.workers.get(name) is not None or getattr(cl, "status", None) is not None and \
                        cl.status.name in ("closing", "closed"):
                    break
                log.warning("cluster: the replacement for worker %s was cancelled before it started; "
                            "asking again", name)
            st["replaced"] = st.get("replaced", 0) + (cl.workers.get(name) is not None)
        except Exception as e:  # noqa: BLE001 (a watcher must not take the cluster down)
            log.warning("cluster: cancelling crash-looping worker %s failed: %r", name, e)

    async def note(name, jid):
        """A restart short of `limit`: say so at once when the worker's own nanny killed it for
        memory (Kilts 37299226: four 32 GB workers killed at 95% in round 1, their shards run
        again, and nothing in the coordinator's log said why the pass slowed)."""
        try:
            logs = getattr(cl, "dfeols_log_directory", None)
            kills = await asyncio.get_running_loop().run_in_executor(None, memory_kills, logs, jid)
            if kills and kills > st["noted"].get(jid, 0):
                st["noted"][jid] = kills
                log.warning("cluster: worker %s (job %s) was restarted by its own nanny past the worker's "
                            "memory limit (%d such restart(s) in its log): a task needs more memory than "
                            "a worker has, and what it was running is run again. Larger workers, or "
                            "smaller shards, avoid it", name, jid or "-", kills)
        except Exception as e:  # noqa: BLE001 (a watcher must not take the cluster down)
            log.debug("cluster: reading worker %s's log for memory restarts failed: %r", name, e)

    class Guard(SchedulerPlugin):
        name = "dfeols-restart-guard"

        def add_worker(self, scheduler=None, worker=None, **kw):
            ws = scheduler.workers.get(worker) if scheduler is not None else None
            if ws is None:
                return
            name = ws.name
            job = cl.workers.get(name)
            ident = None if job is None else (getattr(job, "job_id", None) or id(job))
            rec = st["starts"].get(name)
            # a new job under the same name (a replacement) starts a new count; a first
            # registration may come before the cluster records its job (LocalCluster's nanny)
            if rec is None or (ident is not None and rec["job"] is not None and rec["job"] != ident):
                rec = st["starts"][name] = {"job": ident, "times": [], "done": False}
            rec["job"] = rec["job"] if ident is None else ident
            if rec["done"]:
                return
            now = clock()
            times = rec["times"]
            times.append(now)
            if restarts_due(times, now, limit, window):
                rec["done"] = True
                n = sum(1 for t in times[1:] if now - t <= window)
                t = asyncio.ensure_future(act(name, getattr(job, "job_id", None), n))
            elif len(times) > 1:  # restarted, not yet often enough to act on
                t = asyncio.ensure_future(note(name, getattr(job, "job_id", None)))
            else:
                return
            st["tasks"].add(t)
            t.add_done_callback(st["tasks"].discard)

    if limit <= 0:
        return
    cl.scheduler.add_plugin(Guard())
    cl.dfeols_restart_guard = st


def queue_wait(waits: list[float], prior: float, pending: float = 0.0) -> float:
    """The queue wait to plan for: the median of the last 20 (submit to connect; `prior` until
    one is seen), or the age of the oldest worker still waiting if longer (`pending`). A wait in
    progress counts: H L1 (OSCER 36391325, 2026-11-23) kept planning for the 14 min it had seen
    while its replacements waited 16 min to 3 h, and the pool fell to 6 of 40 for an hour.

    The median, not the longest: one job that waits hours (OSCER does that to about one in ten)
    set the lead for every worker for the next 20 arrivals, so replacements came long before
    the workers they replaced were due and those were retired early (`over_limit`), each one's
    replacement asked for an hour too soon in turn: Kilts 37334710 (2026-12-29) retired 331
    workers in 7 h from a pool of 60, about 76 min into lives of 2 h 24 min to 3 h, and ran 69
    of 60 for most of each pass. The 1.25 x and 5 min in `queue_lead` cover the spread."""
    if waits:
        recent = sorted(waits[-20:])
        k = len(recent)
        seen = recent[k // 2] if k % 2 else 0.5 * (recent[k // 2 - 1] + recent[k // 2])
    else:
        seen = prior
    return max(seen, pending)


def waiting_for(planned: dict, connected: dict, now: float) -> float:
    """Age of the oldest worker job still in the queue that no job planned with it or later has
    overtaken (0 if none): `planned` {name: time first planned} of the jobs not yet connected,
    `connected` {name: time first planned} of those that have. A job that another overtook is stuck
    behind something of its own, not a measure of the queue a new job faces: counting it (Kilts
    37334710) held the lead at half a lifetime for hours while replacements came in minutes."""
    last = max(connected.values(), default=None)
    ages = [now - t for t in planned.values() if last is None or t > last]
    return max(ages, default=0.0)


def queue_lead(waits: list[float], prior: float, life: float, pending: float = 0.0,
               cap: float = 0.75) -> float:
    """Seconds before a worker's retirement to ask for its replacement: 1.25 x `queue_wait` plus
    5 min, at most `cap` x a worker's lifetime. Asking early is not free: a replacement that comes
    early retires the worker it replaces at the next pass (`over_limit`), cutting its life short
    and costing a job start and a cold CG cache; one that comes late leaves the pool one short.

    The cap was half a lifetime until 2027-01-02. It binds only when the wait is over about 0.4
    of a life, which is when the pool runs short: Kilts 37443764 (median waits up to 4.5 h)
    held the lead at 94 min and its pool fell from about 104 of 150 to 49. Simulated (150
    workers, 8 h, 3.5 h median wait), 0.75 kept a mean pool of 149 (min 120) against 136 (min 96),
    for about 6% of worker-hours cut short. The median wait (`queue_wait`), not the cap, is what
    stops one long wait pulling every replacement forward."""
    return min(1.25 * queue_wait(waits, prior, pending) + 300.0, float(cap) * life)


def retiring(connected: dict, now: float, life: float, stagger: float, lead: float,
             work_left: float | None, grace: float = 600.0, early_by: float = 0.0,
             ends: dict | None = None) -> set:
    """Names of connected workers (name -> time first seen) that retire at their lifetime within
    `lead` s and that the work outlasts: replacements to ask for now.

    A worker retires between lifetime - stagger and lifetime + stagger after it started; it
    counts from `lead` before the earliest until `grace` after the latest (then it is late, and
    adaptive scaling treats any extra as surplus). `work_left` None (no run reporting) counts as
    work to come. `early_by`: workers may retire up to this much sooner (the executor's
    retire_at_pass retires them before a pass of about this length, not during it). `ends`:
    {name: time its lifetime ends}, for the workers whose own lifetime is known (the executor
    asks them before each pass): those count from it, not from the earliest the window allows,
    which was up to 2 x stagger (36 min of a 3-h life) early."""
    out = set()
    ends = ends or {}
    for n, t0 in connected.items():
        if n in ends:
            early, late = ends[n] - early_by, ends[n] + grace
        else:
            early, late = t0 + life - stagger - early_by, t0 + life + stagger + grace
        if early - lead <= now <= late and (work_left is None or work_left > max(early - now, 0) + 300):
            out.add(n)
    return out


SPARES_WAIT_S = 900.0  # queue waits up to this keep the cap at 10%; longer ones scale it


def spares_cap(max_workers: int, n: int | None = None, wait: float = 0.0) -> int:
    """Most replacements asked for ahead at once: `n` if given, else 10% of max_workers (at
    least 1), scaled by `wait` / 15 min once the queue wait is longer, up to half of
    max_workers. Dask draws each worker's lifetime at random within the window, so every worker
    of a pool that started together comes due at once: uncapped, H L2 (OSCER 36358879,
    2026-11-21) asked for 40 at 21:44 and ran 79 workers for 2 h, slower than 40
    (/scratch-bound). But a spare that starts early costs its overlap, linear in time, while a
    worker short for a long wait costs more the longer the wait (Ted, 2026-11-23): so long
    waits get more spares, which mostly wait in the queue rather than run."""
    if n is not None:
        return max(int(n), 0)
    base = max(int(round(0.1 * max_workers)), 1)
    scaled = int(math.ceil(base * max(1.0, wait / SPARES_WAIT_S)))
    return min(scaled, max(max_workers // 2, base))


def braked(waits: list[float], quick: float, k: int = 2, pending: float = 0.0) -> bool:
    """The last k queue waits were all within `quick` s, and no worker has been waiting longer:
    workers start at once, so none are asked for ahead (a retiring worker is replaced after it
    leaves)."""
    return len(waits) >= k and max(waits[-k:]) <= quick and pending <= quick


def _replace_ahead(cl, max_workers: int, prior_wait: float, clock=time.time,
                   max_spares: int | None = None, quick_wait: float = 180.0,
                   lead_cap: float = 0.75) -> None:
    """Add, to adaptive scaling's target, one worker for each worker about to retire at its
    lifetime while the work outlasts it, so the replacement waits in the queue while the old
    worker still runs; at most `spares_cap` at once, and none while the last two queue waits
    were within `quick_wait` s (`braked`). A worker still waiting counts as a wait in progress,
    so a slow queue lengthens the lead and raises the cap while it lasts. It is computed on each adapt tick, so the extra drops
    the moment the old worker leaves. Queue waits are measured per job (first in the plan to
    first connected)."""
    ad = getattr(cl, "_adaptive", None)
    life, stagger = getattr(cl, "dfeols_lifetime", (None, None))
    if ad is None or life is None or not hasattr(ad, "safe_target"):
        log.warning("cluster: cannot ask for replacements ahead of retirement (no adaptive scaling)")
        return
    orig = ad.safe_target
    st = {"planned": {}, "seen": {}, "waits": [], "extra": 0, "braked": False, "cap": 0}

    async def safe_target():
        n = await orig()
        try:
            from . import progress

            now = clock()
            plan, seen = set(ad.plan), set(ad.observed)
            for x in plan:
                st["planned"].setdefault(x, now)
            for x in seen:
                if x not in st["seen"]:
                    st["seen"][x] = now
                    if x in st["planned"]:
                        st["waits"].append(now - st["planned"][x])
            for d in ("planned", "seen"):  # forget workers gone from both
                for x in [x for x in st[d] if x not in plan and x not in seen]:
                    del st[d][x]
            wl = progress.WORK_LEFT
            # None (no run reporting, or its total not known yet, e.g. in the singleton passes)
            # counts as work to come; so does a driver that runs more fits after this one
            # (PoolHold.open_ended: fit_glm's IRLS iterations each report only their own fit)
            hold = getattr(cl, "dfeols_pool_hold", None)
            work_left = wl[1] - (now - wl[0]) if wl and wl[1] is not None and now - wl[0] < 600 else None
            if hold is not None and hold.open_ended:
                work_left = None
            # the oldest worker still in the queue: never connected. One that connected and left
            # (lifetime, failure) can sit in the plan a tick longer, and counted from when it was
            # first planned it looked like hours in the queue: BYZ jackknife 37164698
            # (2026-12-21) saw "waited 177 min" 6 s after a worker planned 177 min earlier
            # retired, when no job had waited over 60, and asked for 20 ahead, half a lifetime
            # early; queued jobs aren't withdrawn while a fit holds the pool, so the pool ran
            # 60 of 40
            waiting = {x: st["planned"][x] for x in plan - seen if x in st["planned"] and x not in st["seen"]}
            came = {x: st["planned"][x] for x in st["seen"] if x in st["planned"]}
            pending = waiting_for(waiting, came, now)
            lead = queue_lead(st["waits"], prior_wait, life, pending, lead_cap)
            st["lead"] = lead
            cap = spares_cap(max_workers, max_spares, queue_wait(st["waits"], prior_wait, pending))
            # retire_at_pass retires a worker before a pass its lifetime would end in: up to a
            # pass sooner, and never for a pass over a quarter of its life (DaskExecutor)
            early_by = min(1.25 * float(getattr(cl, "dfeols_pass_seconds", 0.0) or 0.0), 0.25 * life)
            due = retiring({x: st["seen"][x] for x in seen if x in st["seen"]}, now, life, stagger, lead,
                           work_left, early_by=early_by, ends=getattr(cl, "dfeols_worker_ends", None))
            brake = braked(st["waits"], quick_wait, pending=pending)
            if brake != st["braked"]:
                # it flips every few minutes while queue waits hover near quick_wait (fpp cbin
                # 2026-12-03: 40 lines in 90 min): debug
                log.debug("cluster: the last 2 queue waits were %s %.0f min: %s", "within" if brake else "not all within",
                         quick_wait / 60, "replacements only after workers leave" if brake
                         else f"asking for replacements ahead again (at most {cap} at once)")
                st["braked"] = brake
            if cap > st["cap"] and st["cap"]:
                # the cap grows a step every few minutes while a worker waits (36513846: a line
                # every ~4 min between the progress rows): printed the first time, then at most
                # every QUEUE_NOTE_S
                quiet = now - st.get("cap_said", -QUEUE_NOTE_S) < QUEUE_NOTE_S
                (log.debug if quiet else pool_log.info)(
                    "a worker has waited %.0f min in the queue: asking for replacements %.0f min "
                    "ahead, at most %d at once", pending / 60, lead / 60, cap)
                if not quiet:
                    st["cap_said"] = now
            st["cap"] = cap
            extra = 0 if brake else min(len(due), cap, max_workers)
            target = n + extra
            ceil = getattr(cl, "dfeols_pool_ceiling", None)
            if ceil is not None:  # replacements only for workers that would take it below the ceiling
                ceil.observe(now, len(seen))
                target, extra = ceil.clip(n, extra, len(plan), len(due))
            if extra > st["extra"]:
                # routine on a long fit (36606965: every few minutes): in the pool log at most
                # every QUEUE_NOTE_S, so a run shows what set its lead (37334710 could not)
                quiet = now - st.get("ask_said", -QUEUE_NOTE_S) < QUEUE_NOTE_S
                if not quiet:
                    st["ask_said"] = now
                (log.debug if quiet else pool_log.info)(
                    "%d worker(s) retire within %.0f min: asking for %d replacement(s) now, %d ahead "
                    "in all (at most %d; median queue wait %.0f min, oldest still waiting %.0f min)",
                         len(due), lead / 60, extra - st["extra"], extra, cap,
                         queue_wait(st["waits"], prior_wait) / 60, pending / 60)
            st["extra"] = extra
            return target
        except Exception as e:  # noqa: BLE001 (never take adaptive scaling down)
            log.warning("cluster: replacing retiring workers ahead failed: %r", e)
            return n

    ad.safe_target = safe_target
    cl.dfeols_replace_ahead = st


class PoolHold:
    """Keep the workers a multi-pass driver asked for while it runs (DaskExecutor.keep_pool).

    Adaptive scaling releases a worker that has been idle `idle_minutes`. In one pass's tail
    (fewer tasks left than workers) the idle ones go, and the next pass waits in the queue for
    them again. OSCER 36487273 (2026-11-28, fit_glm Poisson on BACI, 158 shards): IRLS iteration
    1's last few shards ran 15+ min, the pool fell from 17 to 14 and on, while the replacements
    then waited ~30 min in the queue, and fit_glm runs ~20 such iterations.

    While a hold is in place, adapt's target is at least the highest it has been since the
    outermost hold began (`peak`, within max_workers as adapt's own is), so the pool keeps
    the size the fit's busiest pass wanted, between passes and across the fits of a driver
    such as fit_glm. Workers that leave at their lifetime are replaced as before (the target
    still counts them); the IO ceiling still clips it (PoolCeiling.clip: never refills above
    the ceiling). When the last hold ends, `peak` is forgotten and idle workers are released
    after `idle_minutes` again.

    A hold is `open_ended` when the driver runs more fits than the current progress report
    knows of (fit_glm, lpm_dthazard, a caller's own `keep_pool()`): replace-ahead then counts
    the work as lasting, instead of letting retiring workers go at the end of one IRLS fit."""

    def __init__(self):
        self.holds: list[bool] = []  # one per active hold: open_ended
        self.peak = 0
        self.held = 0  # workers above adapt's own target on the last tick, for the log

    @property
    def active(self) -> bool:
        return bool(self.holds)

    @property
    def open_ended(self) -> bool:
        return any(self.holds)

    def enter(self, open_ended: bool = False) -> None:
        self.holds.append(bool(open_ended))

    def exit(self) -> None:
        if self.holds:
            self.holds.pop()
        if not self.holds:
            if self.held:
                # debug: a fit_glm or a driver's next fit usually takes the hold back at once
                # (BYZ 37164698 logged "the fit is done" between prep and fit_glm)
                log.debug("cluster: no pass holds the pool now; idle workers go after idle_minutes again")
            self.peak, self.held = 0, 0

    def target(self, n: int) -> int:
        """Adapt's target `n` under the hold."""
        if not self.holds:
            return n
        self.peak = max(self.peak, int(n))
        held = self.peak - n
        if held > 0 and not self.held:
            log.debug("cluster: keeping %d idle worker(s) between passes (adapt alone wants %d of %d); "
                     "the fit has more passes to run", held, n, self.peak)
        self.held = max(held, 0)
        return max(n, self.peak)


def _pool_hold(cl) -> PoolHold | None:
    """Install a PoolHold on an adaptive cluster (`cl.dfeols_pool_hold`), wrapping adaptive
    scaling's target. Install it before replace-ahead and the IO ceiling, which wrap it."""
    ad = getattr(cl, "_adaptive", None)
    if ad is None or not hasattr(ad, "safe_target"):
        log.warning("cluster: cannot hold the pool between passes (no adaptive scaling)")
        return None
    hold = PoolHold()
    orig = ad.safe_target

    async def safe_target():
        n = await orig()
        try:
            return hold.target(n)
        except Exception as e:  # noqa: BLE001 (never take adaptive scaling down)
            log.warning("cluster: holding the pool failed: %r", e)
            return n

    ad.safe_target = safe_target
    cl.dfeols_pool_hold = hold
    return hold


def keep_seconds(waits: list[float], prior: float, pending: float, floor: float, cap: float) -> float:
    """How long an idle worker is kept before adaptive scaling releases it: 1.25 x the queue
    wait a replacement would face (`queue_wait`), at least `floor` (idle_minutes) and at most
    `cap` (keep_cap_minutes). Ted 2026-12-08: on OSCER only CPUs are billed and a user far over
    their share gains no priority from handing back an idle worker, while its replacement
    waits 45 min or more, so keep it about as long as a new one would take to come."""
    return max(floor, min(1.25 * queue_wait(waits, prior, pending), cap))


def _pool_keep(cl, interval: float, floor: float, cap: float, prior_wait: float,
               clock=time.time) -> dict | None:
    """Wrap adaptive scaling's scale-down (`recommendations`) so that

    - an idle worker is released only after `keep_seconds` (its wait_count follows the
      measured queue waits, which replace-ahead records), and
    - while a fit holds the pool (PoolHold active), a worker job still waiting in the queue is
      never withdrawn: only connected idle workers over the target are released (queued jobs
      don't count against them, so a slow queue never empties the pool).

    Dask withdraws queued jobs first when its target falls below the plan (OSCER 2026-12-07:
    ~480 queued workers withdrawn mid-fit after 15-145 min in the queue, then asked for again,
    as replace-ahead's extra rose and fell). A queued job costs no usage; one that starts
    when no longer needed is idle and released after the keep time like any other."""
    ad = getattr(cl, "_adaptive", None)
    if ad is None or not hasattr(ad, "recommendations"):
        return None
    orig = ad.recommendations
    st = {"keep": floor, "said": None}

    def keep_now() -> float:
        ra = getattr(cl, "dfeols_replace_ahead", None)
        if not ra:
            return floor
        now = clock()
        planned, seen = ra.get("planned", {}), ra.get("seen", {})
        waiting = {x: t for x, t in planned.items() if x not in seen}
        came = {x: t for x, t in planned.items() if x in seen}
        return keep_seconds(ra.get("waits", []), prior_wait, waiting_for(waiting, came, now), floor, cap)

    async def recommendations(target: int) -> dict:
        try:
            keep = keep_now()
            ad.wait_count = max(int(math.ceil(keep / interval)), 1)
            if st["said"] is None or abs(keep - st["said"]) >= 300:
                # info the first time and on reaching the cap; the steps between are debug
                # (BYZ 37164698: a line every 4 min as a queued worker's wait grew, 38 to 56 min;
                # the queue-wait note says why)
                at_cap = keep >= cap and (st["said"] or 0) < cap
                (pool_log.info if st["said"] is None or at_cap else log.debug)(
                    "idle workers are kept %.0f min (1.25 x the queue wait, %.0f-%.0f min)",
                    keep / 60, floor / 60, cap / 60)
                st["said"] = keep
            st["keep"] = keep
            hold = getattr(cl, "dfeols_pool_hold", None)
            if hold is None or not hold.active or target >= len(ad.plan):
                return await orig(target)
            if len(ad.plan) != len(ad.requested) and getattr(ad, "cluster", None) is not None:
                await ad.cluster  # as Adaptive.recommendations: plan and requested in sync first
            plan, observed = ad.plan, ad.observed
            if target >= len(plan):
                return await orig(target)
            # target < plan while a fit runs: close connected idle workers only, never queued
            # jobs, and only those over the target. The queued jobs don't count against the
            # connected ones: subtracting them (plan - target) closed running workers to make
            # room for jobs still in the queue, and BYZ jackknife 37164698 (2026-12-22) went
            # from 20 workers to 0 at 07:41:50 with 41 jobs queued (target 40), then sat 4.7 h
            # with none until the first started at 12:02
            connected = set(observed) & set(plan)
            if len(connected) <= target:
                for k in list(ad.close_counts):
                    del ad.close_counts[k]
                return {"status": "same"}
            to_close = set(await ad.workers_to_close(target=max(int(target), 0)))
            to_close &= connected
            firm = set()
            for x in to_close:
                ad.close_counts[x] += 1
                if ad.close_counts[x] >= ad.wait_count:
                    firm.add(x)
            for k in list(ad.close_counts):
                if k in firm or k not in to_close:
                    del ad.close_counts[k]
            return {"status": "down", "workers": list(firm)} if firm else {"status": "same"}
        except Exception as e:  # noqa: BLE001 (never stop adaptive scaling)
            log.warning("cluster: keeping queued and idle workers failed: %r", e)
            return await orig(target)

    ad.recommendations = recommendations
    cl.dfeols_pool_keep = st
    return st


def _progress_passes() -> dict | None:
    from . import progress

    return progress.PASSES


class PoolCeiling:
    """A soft ceiling on the pool once more workers stop adding rows/s (the shared filesystem
    saturates).

    D11 H on OSCER (/scratch-bound) ran at 26-27M rows/s with 40 workers, ~22M with 74-79 and
    28-30M with 23-24: past ~25-30 workers, more of them wait on reads and add contention.

    Each adapt tick `observe` notes the connected workers and the latest progress counters
    (progress.PASSES). Within one pass type (CG steps share one), a window of `window_s`
    becomes a sample (mean workers, rows/s) when the pool held steady (within 10%, or 1
    worker), at least MIN_TASKS tasks finished in it and tasks were waiting to run for 80% of
    it (not a stage's tail). The pool drifts on its own as workers retire and replacements
    arrive, so nothing is probed. When a sample with at least `larger` more workers than
    another of the same pass type, within `pair_s` of it, gained under `gain` rows/s, the
    smaller pool (at least `min_workers`) becomes the ceiling for the rest of the fit: workers
    retiring above it aren't replaced, and no queued job is cancelled (`clip`); connected
    workers over it retire before the next pass (DaskExecutor._retire_due). It comes off when a
    sample at or below it beats the saturated rate by `lift` (the filesystem got faster: other
    jobs on it ended), or a new fit starts."""

    MIN_TASKS = 20
    STEADY = 0.10
    BUSY = 0.8
    STALE_S = 180.0  # progress counters older than this: no run reporting

    def __init__(self, min_workers: int = 1, larger: float = 0.20, gain: float = 0.05,
                 window_s: float = 600.0, lift: float = 0.25, pair_s: float = 7200.0, passes=None):
        self.min_workers = max(int(min_workers), 1)
        self.larger, self.gain, self.window_s, self.lift, self.pair_s = larger, gain, window_s, lift, pair_s
        self._passes = passes or _progress_passes
        self.ceiling: int | None = None
        self.saturated: tuple[str, float] | None = None  # (pass type, rows/s) when it was set
        self.samples: list[dict] = []
        self.window: dict | None = None
        self.run = None
        # workers a parked pass runs on (DaskExecutor sets it for the pass, None after): the
        # samples then count those, not every worker connected
        self.active: int | None = None

    def parks(self, kind: str) -> int | None:
        """Workers a pass of `kind` (progress.stage_kind) runs on while the ceiling holds: the
        ceiling (at least min_workers) for the pass type it was measured on; None for any other
        type, or with no ceiling. The rest stay connected and idle for the other stages
        (DaskExecutor parking), which may still gain from more workers."""
        if self.ceiling is None or not self.saturated or self.saturated[0] != kind:
            return None
        return max(int(self.ceiling), self.min_workers)

    # --- samples -----------------------------------------------------------
    def observe(self, now: float, workers: int) -> None:
        ps = self._passes()
        if not ps or now - ps["t"] > self.STALE_S or ps.get("stage") is None:
            self.window = None
            return
        if ps["run"] != self.run:  # a new fit: what the last one measured no longer applies
            if self.ceiling is not None:
                pool_log.info("IO ceiling of %d workers lifted: a new fit started", self.ceiling)
            self.run, self.ceiling, self.saturated, self.samples, self.window = ps["run"], None, None, [], None
        kind = ps["stage"]
        rows, tasks = ps["kinds"].get(kind, (0, 0))
        w = self.window
        if w is None or w["kind"] != kind or rows < w["rows0"]:
            self.window = {"kind": kind, "t0": ps["t"], "rows0": rows, "tasks0": tasks, "t": ps["t"],
                           "rows": rows, "tasks": tasks, "obs": [], "busy": 0}
            w = self.window
        w["obs"].append(min(int(workers), self.active) if self.active else int(workers))
        w["busy"] += ps.get("queued", 0) > 0
        w["t"], w["rows"], w["tasks"] = ps["t"], rows, tasks
        if w["t"] - w["t0"] < self.window_s:
            return
        self.window = {"kind": kind, "t0": w["t"], "rows0": rows, "tasks0": tasks, "t": w["t"],
                       "rows": rows, "tasks": tasks, "obs": [], "busy": 0}
        s = self._sample(w, now)
        if s is not None:
            self.add(s)

    def _sample(self, w: dict, now: float) -> dict | None:
        obs = w["obs"]
        mean = sum(obs) / len(obs)
        if (mean < 1 or max(obs) - min(obs) > max(1.0, self.STEADY * mean)
                or w["tasks"] - w["tasks0"] < self.MIN_TASKS or w["busy"] < self.BUSY * len(obs)):
            return None
        return {"t": now, "kind": w["kind"], "workers": mean, "rate": (w["rows"] - w["rows0"]) / (w["t"] - w["t0"])}

    def add(self, s: dict) -> None:
        """Take one sample (also for tests): lift the ceiling, or set or lower it."""
        self.samples = [x for x in self.samples if s["t"] - x["t"] <= self.pair_s] + [s]
        if self.ceiling is not None and self.saturated and s["kind"] == self.saturated[0] \
                and s["workers"] <= self.ceiling + 0.5 and s["rate"] > (1 + self.lift) * self.saturated[1]:
            pool_log.info("IO ceiling of %d workers lifted: %.0f workers now give %.1fM rows/s in %s, "
                     "over %.0f%% above the %.1fM it saturated at", self.ceiling, s["workers"], s["rate"] / 1e6,
                     s["kind"], 100 * self.lift, self.saturated[1] / 1e6)
            self.ceiling, self.saturated, self.samples = None, None, [s]
            return
        best = None
        same = [x for x in self.samples if x["kind"] == s["kind"]]
        for a in same:
            for b in same:
                if b["workers"] >= (1 + self.larger) * a["workers"] and b["rate"] < (1 + self.gain) * a["rate"]:
                    c = max(int(round(a["workers"])), self.min_workers)
                    if best is None or c < best[0]:
                        best = (c, a, b)
        if best is None or (self.ceiling is not None and best[0] >= self.ceiling):
            return
        c, a, b = best
        pool_log.info("IO ceiling %d workers: in %s, %.0f workers gave %.1fM rows/s and %.0f gave %.1fM "
                 "(%.0f%%+ more workers, under %.0f%% more rows/s); %s passes run on %d workers, the rest "
                 "wait for other stages; workers retiring above %d aren't replaced",
                 c, s["kind"], a["workers"], a["rate"] / 1e6, b["workers"], b["rate"] / 1e6,
                 100 * self.larger, 100 * self.gain, s["kind"], c, c)
        self.ceiling, self.saturated = c, (s["kind"], max(a["rate"], b["rate"]))

    # --- the target ----------------------------------------------------------
    def clip(self, n: int, extra: int, planned: int, due: int) -> tuple[int, int]:
        """Adaptive scaling's target under the ceiling: (target, replacements ahead kept).

        `n` is adapt's own target, `extra` the replacements replace-ahead asks for ahead,
        `planned` the workers asked for (running or queued), `due` those about to retire.
        Never below `planned` because of the ceiling (nothing is cancelled; the pool shrinks as
        workers retire), and replacements ahead only for the ones that would take it below. The
        second value is the replacements ahead the target holds (0 while the pool is still above
        the ceiling plus them), for replace-ahead's log. A target of adapt's at or below the
        ceiling (scaling down while idle) is left alone."""
        lim = max(self.ceiling or 0, self.min_workers)
        if self.ceiling is None or n <= lim:
            return n + extra, extra
        keep = min(extra, max(0, lim - (planned - due)))
        target = max(lim + keep, min(planned, n + extra))
        return target, (keep if lim + keep >= planned else 0)


def _pool_ceiling(cl, p_worker: dict, clock=time.time, passes=None) -> PoolCeiling | None:
    """Install a PoolCeiling on an adaptive cluster from the profile's worker settings. With
    replace-ahead installed it consults the ceiling on its own tick; otherwise this wraps
    adaptive scaling's target itself."""
    ad = getattr(cl, "_adaptive", None)
    if ad is None or not hasattr(ad, "safe_target"):
        log.warning("cluster: cannot set an IO ceiling on the pool (no adaptive scaling)")
        return None
    w = p_worker
    ceil = PoolCeiling(
        min_workers=w.get("min_workers", 1),
        larger=float(w.get("io_ceiling_larger", 0.20)),
        gain=float(w.get("io_ceiling_gain", 0.05)),
        window_s=60 * float(w.get("io_ceiling_window_minutes", 10)),
        lift=float(w.get("io_ceiling_lift", 0.25)),
        pair_s=60 * float(w.get("io_ceiling_pair_minutes", 120)),
        passes=passes,
    )
    cl.dfeols_pool_ceiling = ceil
    if hasattr(cl, "dfeols_replace_ahead"):
        return ceil
    orig = ad.safe_target

    async def safe_target():
        n = await orig()
        try:
            ceil.observe(clock(), len(set(ad.observed)))
            return ceil.clip(n, 0, len(set(ad.plan)), 0)[0]
        except Exception as e:  # noqa: BLE001 (never take adaptive scaling down)
            log.warning("cluster: IO ceiling failed: %r", e)
            return n

    ad.safe_target = safe_target
    return ceil


def _close_on_exit(cl) -> None:
    """Cancel the cluster's worker jobs, queued ones too, when the coordinator ends, including
    by SIGTERM (scancel, or the batch system at walltime). Python's default SIGTERM ends the
    process without cleanup, so the worker jobs still queued started after the coordinator had
    gone and sat until their death timeout."""
    import atexit
    import signal
    import sys
    import threading

    done = {"closed": False}

    def close():
        if done["closed"]:
            return
        done["closed"] = True
        try:
            cl.close(timeout=20)
        except Exception as e:  # pragma: no cover (best effort at exit)
            log.warning("cluster: closing the worker jobs at exit failed: %r", e)

    atexit.register(close)
    if threading.current_thread() is not threading.main_thread():
        return
    prev = signal.getsignal(signal.SIGTERM)
    if prev not in (signal.SIG_DFL, None):
        return  # the caller's own handler: leave it

    def on_term(signum, frame):
        log.warning("cluster: SIGTERM, cancelling the worker jobs")
        close()
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, on_term)


# ---------------------------------------------------- coordinator scripts
def coordinator_script(p: Profile, command: str, job_name: str = "dfeols", output: str | None = None) -> str:
    """A batch script that runs `command` as the long-lived coordinator."""
    c = p.coordinator
    lines = ["#!/usr/bin/env bash"]
    if p.scheduler != "local":
        import importlib

        mod, name = _JOBS[p.scheduler]
        Job = getattr(importlib.import_module(mod), name)
        kw = _job_kwargs(p, c["cores"], c["memory"], c["walltime"], worker=False)
        if c.get("queue"):  # its own partition: a long one, while the workers use a short one
            kw["queue"] = c["queue"]
        if c.get("extra_directives") is not None:  # replace the profile's, e.g. without a node
            # constraint the long partition can't meet (OSCER longjobs has no hdr nodes)
            kw["job_extra_directives"] = list(c["extra_directives"])
        job = Job(scheduler="tcp://0.0.0.0:0", name="coordinator", job_name=job_name, **kw)
        lines.append(job.job_header)
        out = output or f"{job_name}-%j.out"
        if p.scheduler == "slurm":
            lines.append(f"#SBATCH -o {out}")
        elif p.scheduler == "pbs":
            lines.append("#PBS -j oe")  # output: <job_name>.o<jobid> in the submit dir
        elif p.scheduler == "sge":
            lines.append(f"#$ -o {out.replace('%j', '$JOB_ID')}")
        elif p.scheduler == "lsf":
            lines.append(f"#BSUB -o {out.replace('%j', '%J')}")
    lines += ["", "set -eo pipefail"]
    if p.scheduler == "pbs":
        lines.append('cd "${PBS_O_WORKDIR:-.}"')
    lines += list(p.prologue)
    lines += _env_lines(p, c["cores"], c["memory"])
    lines += ["export PYTHONUNBUFFERED=1", f"export DFEOLS_PROFILE={shlex.quote(p.name)}"]
    if p.scheduler == "slurm":
        lines.append("# configless Slurm: a /proc SLURM_CONF breaks nested sbatch")
        lines.append('if [[ "${SLURM_CONF:-}" == /proc/* ]]; then unset SLURM_CONF; fi')
    lines += ["", command, ""]
    return "\n".join(lines)


def job_output_path(output: str, submitted: str) -> str:
    """`output` with Slurm's %j filled in from sbatch's reply ("Submitted batch job 36587807");
    left as <jobid> if the reply has no id."""
    import re

    m = re.search(r"Submitted batch job (\d+)", submitted or "")
    return output.replace("%j", m.group(1) if m else "<jobid>")


def submit(script: str, p: Profile, path: str | os.PathLike | None = None) -> str:
    """Write a job script and submit it; returns the scheduler's output."""
    path = Path(path or f"dfeols-job-{os.getpid()}.sh")
    path.write_text(script)
    path.chmod(0o755)
    if p.scheduler == "local":
        proc = subprocess.Popen(
            ["bash", str(path)],
            stdout=open(Path(path).with_suffix(".out"), "w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return f"started local process {proc.pid}, output in {Path(path).with_suffix('.out')}"
    fix_scheduler_env(p.scheduler)
    cmd = {
        "slurm": ["sbatch", str(path)],
        "pbs": ["qsub", str(path)],
        "sge": ["qsub", str(path)],
        "lsf": ["bsub"],
    }[p.scheduler]
    stdin = open(path) if p.scheduler == "lsf" else None
    r = subprocess.run(cmd, stdin=stdin, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stderr}")
    return r.stdout.strip()
