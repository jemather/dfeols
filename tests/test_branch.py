"""`dfeols submit --build REF`: a venv per commit for branch jobs (dfeols.branch)."""

import os
import subprocess
import sys

import pytest

import dfeols.branch as branch

SHA = "0aeac92" + "1" * 33


CONFIG = """default = "s"
[profiles.s]
scheduler = "slurm"
prologue = [
  "module load P",
  "source $HOME/envs/dfeols/bin/activate",
]
"""


def test_config_with_venv_points_every_activate_at_the_branch():
    out = branch.config_with_venv(CONFIG, "/h/envs/dfeols-abc")
    assert '"source /h/envs/dfeols-abc/bin/activate",' in out and "envs/dfeols/" not in out
    assert branch.config_with_venv('p = [". /a/bin/activate"]', "/v") == 'p = [". /v/bin/activate"]'
    with pytest.raises(ValueError, match="no `source"):
        branch.config_with_venv('p = ["module load P"]', "/v")


def test_resolve():
    assert branch.resolve(SHA) == SHA
    with pytest.raises(ValueError, match="short sha"):
        branch.resolve("0aeac92")


def test_resolve_a_branch_name(monkeypatch):
    out = f"{'2' * 40}\trefs/heads/park-probe-2\n{SHA}\trefs/heads/park-probe\n"
    monkeypatch.setattr(branch.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
    assert branch.resolve("park-probe") == SHA
    with pytest.raises(ValueError, match="push it first"):
        branch.resolve("nope")


def test_build_installs_once_and_checks_the_commit(monkeypatch, tmp_path):
    calls, have = [], {}
    monkeypatch.setattr(branch, "installed_commit", lambda v: have.get(v))
    monkeypatch.setattr(branch, "_constraints", lambda: "numpy==2.1.0\n")
    monkeypatch.setattr(branch, "_extras", lambda: ["amg", "dask"])

    def run(cmd, **k):
        calls.append(cmd)
        if cmd[1:3] == ["-m", "venv"]:
            (tmp_path / f"dfeols-{SHA[:12]}" / "bin").mkdir(parents=True)
            (tmp_path / f"dfeols-{SHA[:12]}" / "bin" / "python").write_text("")
        if "install" in cmd:
            have[tmp_path / f"dfeols-{SHA[:12]}"] = SHA
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(branch.subprocess, "run", run)
    sha, venv = branch.build(SHA, root=tmp_path, log=lambda m: None)
    assert (sha, venv) == (SHA, tmp_path / f"dfeols-{SHA[:12]}")
    assert calls[0] == [sys.executable, "-m", "venv", str(venv)]
    assert calls[1][-1] == f"dfeols[amg,dask] @ git+{branch.GIT_URL}@{SHA}" and "-c" in calls[1]
    # every package of this venv is installed, not only constrained (polars-runtime-64)
    assert calls[1][calls[1].index("-r") + 1] == str(venv / "constraints.txt")
    assert (venv / "constraints.txt").read_text() == "numpy==2.1.0\n"
    assert (venv / branch.DONE).read_text().strip() == SHA
    calls.clear()
    branch.build(SHA, root=tmp_path, log=lambda m: None)  # already there: nothing to do
    assert calls == []


def test_build_installs_again_into_a_venv_an_earlier_build_left(monkeypatch, tmp_path):
    # the commit is there but the build didn't finish (or predates the marker): install again
    venv = tmp_path / f"dfeols-{SHA[:12]}"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("")
    monkeypatch.setattr(branch, "installed_commit", lambda v: SHA)
    monkeypatch.setattr(branch, "_constraints", lambda: "polars-runtime-64==2.0.0\n")
    monkeypatch.setattr(branch, "_extras", lambda: [])
    calls = []
    monkeypatch.setattr(branch.subprocess, "run",
                        lambda cmd, **k: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    branch.build(SHA, root=tmp_path, log=lambda m: None)
    assert len(calls) == 1 and "install" in calls[0] and "-r" in calls[0]
    assert (venv / branch.DONE).is_file()
    calls.clear()
    branch.build(SHA, root=tmp_path, log=lambda m: None)
    assert calls == []


def test_build_fails_if_the_venv_holds_another_commit(monkeypatch, tmp_path):
    (tmp_path / f"dfeols-{SHA[:12]}" / "bin").mkdir(parents=True)  # a half-built venv
    (tmp_path / f"dfeols-{SHA[:12]}" / "bin" / "python").write_text("")
    monkeypatch.setattr(branch, "installed_commit", lambda v: "3" * 40)
    monkeypatch.setattr(branch, "_constraints", lambda: "")
    monkeypatch.setattr(branch.subprocess, "run",
                        lambda cmd, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    with pytest.raises(RuntimeError, match="not " + SHA):
        branch.build(SHA, root=tmp_path, log=lambda m: None)


def test_check_line_stops_on_another_build(tmp_path):
    # the line runs in bash in the job script; here in this venv, whose commit isn't SHA
    r = subprocess.run(["bash", "-c", branch.check_line(SHA)], capture_output=True, text=True,
                       env={"PATH": f"{sys.prefix}/bin:/usr/bin:/bin",
                            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})
    assert r.returncode != 0 and f"not {SHA}: stopping" in r.stderr


def test_submit_build_gives_the_job_a_config_with_the_branch_venv(monkeypatch, tmp_path):
    import dfeols.cli as cli
    import dfeols.cluster

    cfg = tmp_path / "c.toml"
    cfg.write_text(CONFIG.replace('scheduler = "slurm"', f'scheduler = "slurm"\nscratch = "{tmp_path}"'))
    monkeypatch.setenv("DFEOLS_CONFIG", str(cfg))  # submit changes it; undone after the test
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run.py").write_text("")
    venv = tmp_path / f"dfeols-{SHA[:12]}"
    monkeypatch.setattr(branch, "build", lambda ref: (SHA, venv))
    seen = {}

    def fake_script(p, cmd, **k):
        seen.update(p=p, cmd=cmd)
        return cmd

    monkeypatch.setattr(dfeols.cluster, "coordinator_script", fake_script)
    monkeypatch.setattr(cli, "_submit_and_report", lambda *a: None)
    cli.main(["submit", "run.py", "--build", "park-probe", "--", "--x", "1"])
    conf = tmp_path / "jobs" / f"config-{SHA[:12]}.toml"
    assert f"source {venv}/bin/activate" in conf.read_text()
    assert seen["p"].prologue == ["module load P", f"source {venv}/bin/activate"]  # the coordinator
    lines = seen["cmd"].splitlines()
    assert lines[0] == f"export DFEOLS_CONFIG={conf}"  # its workers, whatever dfeols it runs
    assert lines[1] == branch.check_line(SHA)
    assert lines[-1].endswith("run.py --x 1")


def test_extras_are_the_ones_this_venv_has():
    import importlib.metadata as md

    have = branch._extras()
    assert not {"test", "docs", "dev"} & set(have)
    try:
        md.version("distributed"), md.version("dask_jobqueue")
        assert "dask" in have
    except md.PackageNotFoundError:
        assert "dask" not in have
