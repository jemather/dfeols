"""dfeols fits without pyfixest installed: it's an extra (`compare`), for comparisons only."""

import subprocess
import sys
from pathlib import Path

CODE = r"""
import sys
sys.modules["pyfixest"] = None  # as if not installed: any import of it raises ImportError
sys.path.insert(0, sys.argv[2])
import numpy as np, polars as pl
import dfeols
from simdata import sim_panel
ds = dfeols.prep(sim_panel(), shard_dir=sys.argv[1] + "/s", partition="id_a",
                 fixed_effects=["spell", "week", "id_a"], clusters=["id_a"], target_rows=3000)
r = dfeols.fit(ds, "eng ~ posts + feat | spell + week + id_a", cluster="id_a",
               workdir=sys.argv[1] + "/w", log_every=1e9)
assert np.all(np.isfinite(r.coef())) and np.all(np.isfinite(np.diag(r.vcov())))
assert "pyfixest" not in {m.split(".")[0] for m, v in sys.modules.items() if v is not None}
print("ok")
"""


def test_fit_without_pyfixest(tmp_path):
    r = subprocess.run([sys.executable, "-c", CODE, str(tmp_path), str(Path(__file__).parent)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
