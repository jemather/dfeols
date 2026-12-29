"""Command-line entry point: argument handling that needs no scheduler."""

from pathlib import Path

import pytest

import dfeols
from dfeols.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert dfeols.__version__ in capsys.readouterr().out


def test_unknown_args_rejected_outside_bench():
    # `dfeols bench` forwards unknown options to the benchmark; other commands must not
    with pytest.raises(SystemExit) as e:
        main(["status", ".", "--no-such-option"])
    assert e.value.code == 2


def test_profile_object_takes_overrides(monkeypatch, tmp_path):
    # executor(prof, max_workers=...) used to drop overrides when given a Profile
    monkeypatch.setenv("DFEOLS_CONFIG", str(tmp_path / "none.toml"))
    p = dfeols.profile("local")
    q = p.with_overrides(max_workers=3, scratch="/x", queue=None)
    assert q.worker["max_workers"] == 3 and q.scratch == "/x"
    assert p.worker["max_workers"] != 3 and p.scratch is None
    assert p.with_overrides() is p
    assert dfeols.profile("local", max_workers=3, scratch="/x") == q


@pytest.mark.parametrize(
    "argv, profile, name, cmd_end",
    [
        # the documented form: options after the script, script args after --
        (["submit", "run.py", "--profile", "oscer", "--", "/data/x"], "oscer", "dfeols", "run.py /data/x"),
        (["submit", "--profile", "oscer", "run.py", "--", "/data/x"], "oscer", "dfeols", "run.py /data/x"),
        (
            ["submit", "run.py", "--name", "job", "--profile", "p", "--", "--profile", "q"],
            "p",
            "job",
            "run.py --profile q",
        ),
        (["submit", "run.py", "a", "--flag"], None, "dfeols", "run.py a --flag"),
    ],
)
def test_submit_options_after_script(monkeypatch, tmp_path, argv, profile, name, cmd_end):
    # REMAINDER used to pass `--profile oscer` to the script as its first argument
    import dfeols.cli as cli
    import dfeols.cluster
    import dfeols.site

    seen = {}
    real = dfeols.site.profile
    monkeypatch.setenv("DFEOLS_CONFIG", str(tmp_path / "none.toml"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run.py").write_text("")

    def fake_profile(n=None, **k):
        seen["p"] = n
        return real("local", scratch=str(tmp_path))

    monkeypatch.setattr(dfeols.site, "profile", fake_profile)

    def fake_script(p, cmd, **k):
        seen.update(cmd=cmd, **k)
        return cmd

    monkeypatch.setattr(dfeols.cluster, "coordinator_script", fake_script)
    monkeypatch.setattr(cli, "_submit_and_report", lambda *a: None)
    main(argv)
    assert seen["p"] == profile and seen["job_name"] == name
    assert seen["cmd"].endswith(cmd_end)


def test_submit_checks_the_script_and_sets_coordinator_memory(monkeypatch, tmp_path):
    import dfeols.cli as cli
    import dfeols.cluster

    monkeypatch.setenv("DFEOLS_CONFIG", str(tmp_path / "none.toml"))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no script at"):
        main(["submit", "missing.py", "--", "x"])
    (tmp_path / "run.py").write_text("")
    seen = {}
    monkeypatch.setattr(dfeols.cluster, "coordinator_script", lambda p, cmd, **k: seen.setdefault("p", p))
    monkeypatch.setattr(cli, "_submit_and_report", lambda *a: None)
    main(["submit", "run.py", "--coordinator-memory", "120G", "--", "x"])
    assert seen["p"].coordinator["memory"] == "120G"


def test_env_lines_pin_polars_spill_to_scratch(tmp_path):
    """Polars 2's streaming engine spills to POLARS_OOC_SPILL_DIR, not POLARS_TEMP_DIR; both
    must point at scratch, not the node's /var/tmp (OSCER job 35945151 ran out of disk)."""
    from dfeols.cluster import _env_lines
    from dfeols.site import Profile

    p = Profile(name="t", scheduler="slurm", queue=None, account=None, project=None,
                scratch=str(tmp_path), prologue=[], interface=None, extra_directives=[],
                env={}, worker={}, coordinator={})
    lines = _env_lines(p, 4, "24GB", worker=True)
    spill = str(tmp_path / "tmp" / "polars")
    host_spill = f"{spill}/spill/$(hostname -s)"
    assert f"export POLARS_TEMP_DIR={spill}" in lines
    assert f"export POLARS_OOC_SPILL_DIR={host_spill}" in lines
    assert lines.index(f"mkdir -p {host_spill}") < lines.index(f"export POLARS_OOC_SPILL_DIR={host_spill}")


def test_env_lines_give_each_host_its_own_spill_dir(tmp_path):
    """Polars removes <spill>/<pid> folders whose pid isn't running on its own node; on a
    shared spill dir a process on another node deleted the coordinator's live folder (FPP job
    36684744). Run the lines in a shell: the spill dir must end in this host's name and exist."""
    import subprocess

    from dfeols.cluster import _env_lines
    from dfeols.site import Profile

    p = Profile(name="t", scheduler="slurm", queue=None, account=None, project=None,
                scratch=str(tmp_path), prologue=[], interface=None, extra_directives=[],
                env={}, worker={}, coordinator={})
    for worker in (True, False):
        script = "\n".join(_env_lines(p, 4, "24GB", worker=worker) + ['echo "$POLARS_OOC_SPILL_DIR"'])
        out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
        host = subprocess.run(["hostname", "-s"], capture_output=True, text=True, check=True)
        spill = Path(out.stdout.strip())
        assert spill == tmp_path / "tmp" / "polars" / "spill" / host.stdout.strip()
        assert spill.is_dir()


def test_submit_sets_the_coordinator_queue_and_walltime(monkeypatch, tmp_path):
    """--coordinator-queue/--coordinator-walltime: the coordinator in a long partition while the
    workers stay in the profile's queue (D11 H 2026-11-19: 48 h on normal nearly ran out)."""
    import dfeols.cli as cli
    import dfeols.cluster

    monkeypatch.setenv("DFEOLS_CONFIG", str(tmp_path / "none.toml"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run.py").write_text("")
    seen = {}
    monkeypatch.setattr(dfeols.cluster, "coordinator_script", lambda p, cmd, **k: seen.setdefault("p", p))
    monkeypatch.setattr(cli, "_submit_and_report", lambda *a: None)
    main(["submit", "run.py", "--coordinator-queue", "longjobs", "--coordinator-walltime", "7-00:00:00",
          "--coordinator-directives=", "--", "x"])
    assert seen["p"].coordinator["queue"] == "longjobs"
    assert seen["p"].coordinator["extra_directives"] == []
    assert seen["p"].coordinator["walltime"] == "7-00:00:00"
    assert seen["p"].coordinator["memory"] == "16GB"  # untouched


def test_coordinator_script_uses_its_own_queue():
    pytest.importorskip("dask_jobqueue")
    from dfeols.cluster import coordinator_script
    from dfeols.site import profile

    p = profile("local", scheduler="slurm", queue="normal")
    own = p.with_overrides(coordinator={**p.coordinator, "queue": "longjobs"})
    assert "#SBATCH -p normal" in coordinator_script(p, "python x.py")
    s = coordinator_script(own, "python x.py")
    assert "#SBATCH -p longjobs" in s and "#SBATCH -p normal" not in s
    # its own directives replace the profile's (longjobs on OSCER has no hdr nodes)
    hdr = p.with_overrides(extra_directives=["--constraint=hdr"])
    assert "--constraint=hdr" in coordinator_script(hdr, "python x.py")
    bare = hdr.with_overrides(coordinator={**hdr.coordinator, "queue": "longjobs", "extra_directives": []})
    assert "--constraint=hdr" not in coordinator_script(bare, "python x.py")


def test_job_output_path_has_the_job_id():
    from dfeols.cluster import job_output_path

    out = "/s/jobs/dfeols-%j.out"
    assert job_output_path(out, "Submitted batch job 36587807") == "/s/jobs/dfeols-36587807.out"
    assert job_output_path(out, "sbatch: warning: x\nSubmitted batch job 12\n") == "/s/jobs/dfeols-12.out"
    assert job_output_path(out, "") == "/s/jobs/dfeols-<jobid>.out"


def test_worker_env_turns_off_dask_spilling(tmp_path):
    """Dask spills results past 70% of a worker's memory on the worker's event loop; GB-sized
    round-1 results so spilled stalled 32 GB workers for minutes (Kilts 37315824). Workers get
    spilling off, the coordinator's job is left alone, and a profile's env still wins."""
    import subprocess

    from dfeols.cluster import _env_lines
    from dfeols.site import Profile

    def prof(env):
        return Profile(name="t", scheduler="slurm", queue=None, account=None, project=None,
                       scratch=str(tmp_path), prologue=[], interface=None, extra_directives=[],
                       env=env, worker={}, coordinator={})

    off = ["export DASK_DISTRIBUTED__WORKER__MEMORY__TARGET=False",
           "export DASK_DISTRIBUTED__WORKER__MEMORY__SPILL=False"]
    w = _env_lines(prof({}), 1, "32GB", worker=True)
    assert all(x in w for x in off)
    assert not any("MEMORY__SPILL" in x for x in _env_lines(prof({}), 1, "32GB"))
    script = "\n".join(w + ["python -c \"import dask, distributed; "
                            "print(dask.config.get('distributed.worker.memory.spill'), "
                            "dask.config.get('distributed.worker.memory.target'))\""])
    import sys
    script = script.replace("python -c", f"{sys.executable} -c")
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]
    back = _env_lines(prof({"DASK_DISTRIBUTED__WORKER__MEMORY__SPILL": "0.7"}), 1, "32GB", worker=True)
    assert back.index("export DASK_DISTRIBUTED__WORKER__MEMORY__SPILL=0.7") > back.index(off[1])
