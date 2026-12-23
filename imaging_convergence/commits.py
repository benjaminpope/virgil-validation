"""The criteria's commit rule, and the manifest every later stage is held to. There is no override."""

import hashlib
import re
import subprocess

from .cases import TABLE_PATH
from .check.simulate import PILOT_ENTROPIES

CRITERIA = "design/imaging_convergence_criteria.md"


class Refused(RuntimeError):
    """The runner will not do this."""


def git(repo, *args):
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise Refused(f"git {' '.join(args)} failed in {repo}: {out.stderr.strip()}")
    return out.stdout.strip()


def resolve_criteria(virgil_repo, claimed=None):
    """The criteria commit (resolved after a fetch) and the file's text at it."""
    git(virgil_repo, "fetch", "--quiet", "origin")
    commit = git(virgil_repo, "log", "-1", "--first-parent", "--format=%H", "origin/main", "--", CRITERIA)
    if not commit:
        raise Refused(f"{CRITERIA} is not on origin/main")
    refs = git(virgil_repo, "for-each-ref", "--format=%(refname)", "refs/heads/main").split()
    for ref in ["HEAD", *refs]:
        if git(virgil_repo, "log", "--format=%H", f"origin/main..{ref}", "--", CRITERIA):
            raise Refused(f"the criteria have an unpushed commit on {ref}")
    if git(virgil_repo, "status", "--porcelain", "--", CRITERIA):
        raise Refused("the criteria have uncommitted edits")
    if claimed is not None and claimed != commit:
        raise Refused(f"the criteria commit is {commit}, not {claimed}")
    return commit, git(virgil_repo, "show", f"{commit}:{CRITERIA}")


def entropy_of(commit):
    """The held-out entropy: the first 8 hex digits of the criteria commit, as an integer."""
    entropy = int(commit[:8], 16)
    if entropy in PILOT_ENTROPIES:
        raise Refused(f"the criteria commit gives the pilot entropy {entropy}")
    return entropy


def case_table_line(text):
    """The commit on the criteria's 'Case-table commit' line, or None where it says 'not set'."""
    lines = re.findall(r"^Case-table commit:\s*(.*?)\.?\s*$", text, re.MULTILINE)
    if len(lines) != 1:
        raise Refused(f"the criteria have {len(lines)} 'Case-table commit' lines")
    value = lines[0].strip("` ")
    if value == "not set":
        return None
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise Refused(f"the case-table commit {value!r} is not a full sha")
    return value


def table_hash(path=TABLE_PATH):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkout(vv_repo):
    """This repository's commit, refused if the code of the test has uncommitted changes."""
    dirty = git(vv_repo, "status", "--porcelain", "--", "imaging_convergence", "src")
    if dirty:
        raise Refused(f"uncommitted changes in the code of the test:\n{dirty}")
    return git(vv_repo, "rev-parse", "HEAD")


def same_code(manifest, vv_repo):
    """A held-out run's every stage runs the code its manifest was made with, unedited."""
    if manifest["held_out"] and checkout(vv_repo) != manifest["vv_commit"]:
        raise Refused(f"the manifest was made with virgil-validation {manifest['vv_commit']}, not this checkout")


def same_virgil(manifest, env, baseline):
    """The virgil that runs is the one the manifest names (full shas); a held-out run must be able to tell."""
    claimed = manifest["baseline_commit" if baseline else "virgil_commit"]
    installed = env["virgil_commit_installed"]
    if installed is None:
        if manifest["held_out"]:
            raise Refused("the installed virgil has no commit to hold to the manifest")
        return
    if installed != claimed or env["virgil_dirty"]:
        state = " with uncommitted changes" if env["virgil_dirty"] else ""
        raise Refused(f"the manifest names virgil {claimed}; {installed}{state} is installed")


def held_out(virgil_repo, vv_repo, claimed=None):
    """The criteria, seeds and case-table commit of a held-out run, or a refusal."""
    commit, text = resolve_criteria(virgil_repo, claimed)
    table_commit = case_table_line(text)
    if table_commit is None:
        raise Refused("the criteria's case-table commit is not set: no held-out run yet")
    head = checkout(vv_repo)
    ours = git(vv_repo, "log", "-1", "--format=%H", "--", "imaging_convergence/cases.toml")
    if ours != table_commit:
        raise Refused(f"the case table is at {ours}, the criteria name {table_commit}")
    git(vv_repo, "fetch", "--quiet", "origin")
    if git(vv_repo, "log", "--format=%H", f"origin/main..{head}"):
        raise Refused(f"virgil-validation {head} is not on its origin/main: a held-out run uses merged code only")
    return {
        "held_out": True,
        "entropy": entropy_of(commit),
        "criteria_commit": commit,
        "case_table_commit": table_commit,
        "vv_commit": head,
    }


def pilot(entropy, vv_repo):
    """A pilot run: entropy 101, 102 or 103 only, and never evidence for H1-H4."""
    if entropy not in PILOT_ENTROPIES:
        raise Refused(f"a pilot uses entropy {PILOT_ENTROPIES}, not {entropy}")
    return {
        "held_out": False,
        "entropy": entropy,
        "criteria_commit": None,
        "case_table_commit": None,
        "vv_commit": git(vv_repo, "rev-parse", "HEAD"),
    }


def verify(manifest, path=TABLE_PATH):
    """What a stage holds a manifest to before it reads or writes anything."""
    if manifest["case_table_sha256"] != table_hash(path):
        raise Refused("cases.toml is not the file the manifest was made with")
    pilot_entropy = manifest["entropy"] in PILOT_ENTROPIES
    if manifest["held_out"]:
        if pilot_entropy or manifest["entropy"] != entropy_of(manifest["criteria_commit"]):
            raise Refused("the held-out entropy does not come from the criteria commit")
        if manifest.get("only"):
            raise Refused("a held-out run has no selection of fits")
        if not manifest.get("case_table_commit"):
            raise Refused("the case-table commit is not set")
    elif not pilot_entropy:
        raise Refused("a pilot uses a pilot entropy")
