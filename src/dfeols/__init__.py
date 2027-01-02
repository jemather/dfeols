# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""dfeols: sharded, elastic high-dimensional fixed-effects OLS and IV for HPC clusters."""

import logging as _logging

from .cluster import executor
from .did2s import did2s
from .dthazard import lpm_dthazard
from .estimate import build_plan, fit
from .etwfe import etwfe, etwfe_aggregate
from .event import event_tests, eventstudy, sunab, sunab_aggregate
from .executors import DaskExecutor, SerialExecutor, keep_pool
from .glm import fit_glm
from .imputation import did_imputation
from .lock import LockedError
from .planner import plan
from .prep import Dataset, prep
from .progress import set_verbosity
from .record import write_collection
from .results import Result
from .session import Session
from .site import profile
from .stack import Equation, Stacked, sample_groups, stack
from .suest import Suest, suest

__all__ = [
    "prep",
    "fit",
    "Dataset",
    "Result",
    "SerialExecutor",
    "DaskExecutor",
    "build_plan",
    "plan",
    "executor",
    "keep_pool",
    "profile",
    "LockedError",
    "write_collection",
    "Session",
    "lpm_dthazard",
    "did2s",
    "did_imputation",
    "etwfe",
    "etwfe_aggregate",
    "sunab",
    "sunab_aggregate",
    "eventstudy",
    "event_tests",
    "stack",
    "Equation",
    "Stacked",
    "sample_groups",
    "suest",
    "Suest",
    "fit_glm",
    "set_verbosity",
]
__version__ = "0.9.0"

_log = _logging.getLogger("dfeols")
if not _log.handlers:
    from .progress import IndentFormatter as _IndentFormatter
    from .progress import LiveAwareHandler as _LiveAwareHandler

    _h = _LiveAwareHandler()
    _h.setFormatter(_IndentFormatter("%(asctime)s %(message)s", "%H:%M:%S"))
    _log.addHandler(_h)
    _log.setLevel(_logging.INFO)
