"""A venv per dfeols commit, for jobs that run a branch (`dfeols submit --build REF`).

One shared venv on a cluster gets reinstalled for whichever job comes next, so a branch job
can start on someone else's build and waste its run (OSCER 2026-11-30: a parking test ran on
main because main had been installed in between). Here each commit gets its own venv,
`<envs>/dfeols-<sha12>`, next to the venv running this command. It's built once, with every
package of the current venv at its version (`pip freeze`, so optional ones such as dask and
Polars' 64-bit runtime come along) plus dfeols at that commit, and reused after. A file written
when the install has finished and checked marks it done, so a venv a failed or older build left
is installed into again, not reused.
The job gets a copy of the config whose prologues source it in place of the profile's venv
(`$DFEOLS_CONFIG`), so the coordinator and its workers run that commit.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

GIT_URL = "https://github.com/jemather/dfeols.git"

_SHA = re.compile(r"[0-9a-f]{40}")
_COMMIT_OF = (
    "import json; from importlib.metadata import distribution as d; "
    "print((json.loads(d('dfeols').read_text('direct_url.json') or '{}')"
    ".get('vcs_info') or {}).get('commit_id', ''))"
)


def resolve(ref: str, url: str = GIT_URL) -> str:
    """A full commit sha for `ref`: a 40-hex sha as is, else a branch or tag on `url`."""
    if _SHA.fullmatch(ref):
        return ref
    if re.fullmatch(r"[0-9a-f]{4,39}", ref):
        raise ValueError(f"{ref!r} looks like a short sha; give the full 40-character sha "
                         "(git rev-parse <ref>) or a branch or tag pushed to the remote")
    r = subprocess.run(["git", "ls-remote", url, ref], capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise RuntimeError(f"git ls-remote {url} {ref} failed:\n{r.stderr.strip()}")
    rows = [l.split("\t") for l in r.stdout.splitlines() if l.strip()]
    # prefer an exact branch, then a tag (peeled ^{} first), as git does
    for want in (f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}", ref):
        for sha, name in rows:
            if name == want:
                return sha
    raise ValueError(f"{ref!r} is not a branch or tag on {url}; push it first")


def venv_for(sha: str, root: str | os.PathLike | None = None) -> Path:
    """`<root>/dfeols-<sha12>`; root defaults to the folder holding the running venv."""
    return Path(root or Path(sys.prefix).parent) / f"dfeols-{sha[:12]}"


def installed_commit(venv: Path) -> str | None:
    """The dfeols commit installed in `venv` (pip's direct_url.json), or None."""
    py = venv / "bin" / "python"
    if not py.exists():
        return None
    r = subprocess.run([str(py), "-c", _COMMIT_OF], capture_output=True, text=True)
    return r.stdout.strip() or None if r.returncode == 0 else None


def _constraints() -> str:
    """This venv's pinned packages (dfeols left out). The branch's venv installs all of them, at
    these versions: as constraints only, packages dfeols doesn't require went missing
    (polars-runtime-64, so plans over 2^32 rows failed; OSCER 2026-12-01)."""
    r = subprocess.run([sys.executable, "-m", "pip", "freeze", "--exclude", "dfeols"],
                       capture_output=True, text=True, check=True)
    return "\n".join(l for l in r.stdout.splitlines() if re.match(r"^[A-Za-z0-9_.\-\[\]]+==", l)) + "\n"


def _extras() -> list[str]:
    """dfeols's extras whose packages are all in this venv (`dask` on a cluster), so the
    branch's venv gets them too. Test, docs and dev tooling and pyfixest (`compare`) aren't
    carried over."""
    import importlib.metadata as md

    try:
        reqs = md.requires("dfeols") or []
    except md.PackageNotFoundError:
        return ["dask"]
    need: dict[str, list[str]] = {}
    for r in reqs:
        m = re.search(r"""extra\s*==\s*["']([^"']+)["']""", r)
        if m:
            need.setdefault(m.group(1), []).append(re.match(r"[A-Za-z0-9_.\-]+", r).group(0))
    have = []
    for extra, pkgs in need.items():
        if extra in ("test", "docs", "dev", "compare"):
            continue
        try:
            for name in pkgs:
                md.version(name)
            have.append(extra)
        except md.PackageNotFoundError:
            pass
    return sorted(have)


DONE = ".dfeols-build"


def _done(venv: Path, sha: str) -> bool:
    f = venv / DONE
    return f.is_file() and f.read_text().strip() == sha


def build(ref: str, url: str = GIT_URL, root=None, log=print) -> tuple[str, Path]:
    """Make sure a venv with dfeols at `ref` exists; returns (sha, venv path)."""
    sha = resolve(ref, url)
    venv = venv_for(sha, root)
    if _done(venv, sha) and installed_commit(venv) == sha:
        log(f"build: {venv} already has dfeols {sha[:12]}")
        return sha, venv
    log(f"build: dfeols {sha[:12]} ({ref}) into {venv}")
    if not (venv / "bin" / "python").exists():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    cons = venv / "constraints.txt"
    cons.write_text(_constraints())
    py = str(venv / "bin" / "python")
    extras = _extras()
    target = f"dfeols[{','.join(extras)}] @ git+{url}@{sha}" if extras else f"dfeols @ git+{url}@{sha}"
    log(f"build: pip install {target}")
    subprocess.run([py, "-m", "pip", "install", "-q", "-r", str(cons), "-c", str(cons), target], check=True)
    got = installed_commit(venv)
    if got != sha:
        raise RuntimeError(f"{venv} has dfeols {got or 'with no git commit'} after the install, not {sha}")
    (venv / DONE).write_text(sha + "\n")
    log(f"build: done, {venv} has dfeols {sha[:12]}")
    return sha, venv


_ACTIVATE = re.compile(r"""((?:source|\.)\s+)[^\s"']*/bin/activate""")


def config_with_venv(text: str, venv: str | os.PathLike) -> str:
    """A config file's text with every `source .../bin/activate` in it pointing at `venv`.

    The job gets this copy through `$DFEOLS_CONFIG`, which every dfeols version reads, so
    the coordinator (running the branch's own code, which may predate `--build`) gives its
    workers the same venv.
    """
    out, n = _ACTIVATE.subn(lambda m: f"{m.group(1)}{venv}/bin/activate", text)
    if not n:
        raise ValueError("the config has no `source .../bin/activate` line in a prologue to "
                         "point at the branch's venv")
    return out


def check_line(sha: str) -> str:
    """A job script line that stops the job unless the active dfeols is at `sha`."""
    code = ("import sys; from dfeols.record import dfeols_source as s; c = s().get('commit'); "
            f"sys.exit(None if c == '{sha}' else f'dfeols is at {{c}}, not {sha}: stopping')")
    return f'python -c "{code}"'
