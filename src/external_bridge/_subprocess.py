"""Run a worker script in another package's own environment, JSON in and out.

Packages with heavy, conflicting or unlicensed dependencies (CANDID,
eht-imaging, MPoL, fouriever, orbitize!) live in their own virtual environments,
.venv-<name>, made by scripts/setup_candid.sh and scripts/setup_external.sh.
Each has a worker script here that imports only that package, NumPy and the
standard library. ``<NAME>_PYTHON`` overrides the interpreter.
"""

import json
import os
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]


# Workers run with one BLAS/OpenMP thread (unless the caller's environment sets the variable). eht-imaging's L-BFGS loop
# makes many small matrix products; on a 4-vCPU GitHub runner, numpy's bundled 4-thread OpenBLAS ran it for over 15
# minutes where one thread takes 115 s (VR-1 runs of 2026-12-08: serial, shard-a and shard-b all timed out at 900 s
# unpinned, all passed in 4-7 min pinned, with identical costs in every run). orbitize! forks its own
# ORBITIZE_NUM_THREADS processes, so a multi-threaded BLAS in each would oversubscribe the job's cores.
SINGLE_THREAD = {"ehtim", "orbitize"}


def venv_root(name):
    """Checkout holding ``.venv-<name>`` and ``.external``: ``ROOT`` directly,
    or the parent repository when ``ROOT`` is a git worktree without its own
    external virtualenvs."""
    if (ROOT / f".venv-{name}").exists():
        return ROOT
    git_entry = ROOT / ".git"
    if git_entry.is_file():
        try:
            text = git_entry.read_text(encoding="utf-8").strip()
        except OSError:
            text = ""
        if text.startswith("gitdir:"):
            gitdir = pathlib.Path(text.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (ROOT / gitdir).resolve()
            if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                main_root = gitdir.parent.parent.parent
                if (main_root / f".venv-{name}").exists():
                    return main_root
    return ROOT


def python(name):
    base = venv_root(name)
    return os.environ.get(f"{name.upper()}_PYTHON", str(base / f".venv-{name}" / "bin" / "python"))


def _env(name):
    """Environment for ``name``'s interpreter: CASA reads its measures data
    from the venv's own casasiteconfig.py (scripts/setup_external.sh)."""
    env = {**os.environ, "MPLBACKEND": "Agg"}
    if name in SINGLE_THREAD:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env.setdefault(var, "1")
    site = venv_root(name) / f".venv-{name}" / "casasiteconfig.py"
    if site.exists():
        env.setdefault("CASASITECONFIG", str(site))
    return env


def available(name, module=None):
    """Whether the configured interpreter (a path or a command on PATH)
    can import the package."""
    try:
        out = subprocess.run([python(name), "-c", f"import {module or name}"], capture_output=True, env=_env(name))
    except OSError:
        return False
    return out.returncode == 0


def version(name, distribution=None):
    code = f"import importlib.metadata as m; print(m.version({(distribution or name)!r}))"
    try:
        out = subprocess.run([python(name), "-c", code], capture_output=True, text=True)
    except OSError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


# Seconds a worker may run when the caller names no timeout. eht-imaging's convergence loop takes 58-117 s
# per call on a GitHub runner with one BLAS thread (130-260 s in the earlier unpinned serial runs); unpinned, it ran
# until the 60-minute job cap (VR-1 shard 5, three times), so an ehtim worker that has not finished in 20 minutes is a
# failure with a message, never a hang and never a skip.
DEFAULT_TIMEOUT = 3600
WORKER_TIMEOUT = {"ehtim": 1200}


def run(name, worker, task, timeout=None):
    """Run ``worker`` (a script in this directory) under ``name``'s
    interpreter with ``task`` (a JSON-serialisable dict) and return its
    JSON result. Raises with the worker's output if it fails, and
    ``RuntimeError`` if it has not finished in ``timeout`` seconds (default
    ``WORKER_TIMEOUT[name]``, else ``DEFAULT_TIMEOUT``); the worker is killed."""
    if timeout is None:
        timeout = WORKER_TIMEOUT.get(name, DEFAULT_TIMEOUT)
    script = pathlib.Path(__file__).with_name(worker)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = pathlib.Path(tmp, "task.json"), pathlib.Path(tmp, "result.json")
        src.write_text(json.dumps(task, default=str))
        env = _env(name)
        try:
            out = subprocess.run(
                [python(name), str(script), str(src), str(dst)],
                capture_output=True, text=True, timeout=timeout, env=env,
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"{name} worker {worker} (task {task.get('task')!r}) timed out after {timeout} s and was killed: "
                "(pinned runner runs take about 1-2 min per call; see WORKER_TIMEOUT)"
            ) from e
        if out.returncode != 0:
            raise RuntimeError(f"{name} worker failed:\n{out.stdout[-3000:]}\n{out.stderr[-3000:]}")
        return json.loads(dst.read_text())
