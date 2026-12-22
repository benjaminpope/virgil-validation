"""VR-1 V05: the seed sweep (src/evidence/seedsweep.py, scripts/seed_sweep.py, design/seed_sweep.yml).

A toy project is swept at the 20 offsets of the design, in subprocesses. Controls: a test that passes only at its
committed seed is flagged; a correctly banded statistical test (alpha=0.01) is not; a test that reads trust/golden.yml is
locked and not run; the collected id set is the same at every offset; seeds passed by a package outside tests/ are not
touched, those passed by ``seed=`` keywords in tests/ are."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(ROOT / "src"))
from evidence import seedsweep  # noqa: E402

sweep = _load("seed_sweep", ROOT / "scripts" / "seed_sweep.py")
DESIGN = sweep.load_design()
SOURCE = "toy-source"

TOY = {
    "tests/test_toy.py": '''
import os
import numpy as np
import pytest
import otherpkg
from helpers import draw, gen_state_via_int

MODULE_RNG = np.random.default_rng(9)  # built at import: never swept

def log(name, value):
    with open(os.environ["TOY_LOG"], "a") as fh:
        fh.write(f"{name} {value}\\n")

@pytest.mark.validates("toy.control", roots=["mathematics"], kind="control")
def test_committed_seed_only():
    # passes at its committed seed, fails for about half of all others
    assert np.random.default_rng(1234).random() > 0.5

@pytest.mark.validates("toy.banded", roots=["mathematics"], alpha=0.01)
def test_banded():
    # the mean of 400 standard normals lies within 2.576 / 20 of 0 in 99 % of draws
    x = np.random.default_rng(7).normal(size=400)
    assert abs(x.mean()) < 2.576 / 20

@pytest.mark.validates("toy.kw", roots=["mathematics"])
def test_keyword_and_helper():
    log("keyword", draw(seed=5))
    log("outside", otherpkg.outside_seed())
    log("entropy", np.random.SeedSequence(11).entropy)
    assert True

@pytest.mark.validates("toy.int", roots=["mathematics"])
def test_int_of_a_swept_keyword():
    log("viaint", gen_state_via_int(seed=5))

@pytest.mark.validates("toy.module", roots=["mathematics"])
def test_module_level_seed():
    assert MODULE_RNG.random() >= 0

@pytest.mark.validates("toy.xfail", roots=["mathematics"], kind="finding")
@pytest.mark.xfail(strict=True, raises=AssertionError)
def test_expected_failure():
    np.random.default_rng(2)
    assert False

@pytest.mark.validates("toy.locked", roots=["mathematics"])
def test_reads_golden():
    assert open("trust/golden.yml").read() and np.random.default_rng(3).random() >= 0

@pytest.mark.validates("toy.plain", roots=["mathematics"])
def test_no_random():
    assert 1 + 1 == 2

@pytest.mark.validates("toy.param", roots=["mathematics"])
@pytest.mark.parametrize("n", [1, 2])
def test_param(n):
    assert np.random.default_rng(n).random() >= 0
''',
    "tests/helpers.py": "import numpy as np\n\ndef draw(seed):\n    return seed\n\ndef gen_state_via_int(seed):\n    return np.random.default_rng(int(seed)).bit_generator.state['state']['state']\n",
    "otherpkg.py": "import numpy as np\n\ndef outside_seed():\n    return np.random.default_rng(5).bit_generator.state['state']['state']\n",
    "pytest.ini": "[pytest]\nmarkers =\n    validates: x\n",
    "trust/golden.yml": "a: 1\n",
}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    for name, text in TOY.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _run(project, k, *extra, source=SOURCE):
    log = project / f"log-{k}.txt"
    log.unlink(missing_ok=True)
    out = project / f"sweep-{k}.jsonl"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(project)]), "TOY_LOG": str(log),
           "PYTHONDONTWRITEBYTECODE": "1", "JAX_PLATFORMS": "cpu"}
    env.pop("VV_SEED_SOURCE", None)
    env.pop("VV_SEED_OFFSET", None)
    if source is not None:
        env["VV_SEED_SOURCE"], env["VV_SEED_OFFSET"] = source, str(k)
    plugin = [] if "seedsweep" in {e.name for e in importlib.metadata.entry_points(group="pytest11")} \
        else ["-p", "evidence.seedsweep"]
    cmd = [sys.executable, "-m", "pytest", *plugin, "tests", "-q", "-p", "no:cacheprovider", "--seed-sweep-out", str(out), *extra]
    proc = subprocess.run(cmd, cwd=project, env=env, capture_output=True, text=True, timeout=300)
    return proc, out, log


def test_the_hash_is_the_registered_formula():
    digest = hashlib.sha256(b"abc:sweep:3").hexdigest()
    assert seedsweep.seed_mask("abc", 3) == int(digest[:8], 16)
    assert seedsweep.swept_seed(1234, "abc", 3) == 1234 ^ int(digest[:8], 16)
    assert seedsweep.seed_mask("abc", 3) != seedsweep.seed_mask("abc", 4)


@pytest.fixture(scope="module")
def swept(project):
    """The toy project at offsets 0 .. 19: ``{k: (process, sweep file, log file)}``."""
    return {k: _run(project, k) for k in range(DESIGN["offsets"])}


@pytest.fixture(scope="module")
def classification(project, tmp_path_factory):
    out = project / "classification.json"
    rc = sweep.main(["classify", "--tests", str(project / "tests"), "--out", str(out), "--args-out", str(project / "args.txt")])
    assert rc == 0
    return out


def test_classification_by_script(classification, project):
    tests = json.loads(classification.read_text())["tests"]
    kinds = {k.split("::")[-1]: v["class"] for k, v in tests.items()}
    assert kinds == {"test_committed_seed_only": "deterministic", "test_banded": "statistical",
                     "test_keyword_and_helper": "deterministic", "test_reads_golden": "locked",
                     "test_param": "deterministic", "test_int_of_a_swept_keyword": "deterministic",
                     "test_module_level_seed": "deterministic", "test_expected_failure": "deterministic"}  # test_no_random constructs no generator: not swept
    assert tests["tests/test_toy.py::test_banded"]["alpha"] == 0.01
    assert not tests["tests/test_toy.py::test_reads_golden"]["swept"]
    assert "test_reads_golden" not in (project / "args.txt").read_text()


def test_flags_and_collected_ids(swept, classification, project):
    for k, (proc, out, _) in swept.items():
        assert out.exists(), proc.stdout + proc.stderr
    runs = sweep.read_results([out for _, out, _ in swept.values()])
    sweep.check_runs(runs, DESIGN)  # refuses unless every offset is there and the id sets agree
    ids = [tuple(h["ids"]) for h, _, _ in runs]
    assert ids[0] == ids[1] == ids[2] and len(set(ids)) == 1
    assert len(ids[0]) == 10  # ten tests: nine functions, one parametrized twice
    result = project / "sweep.json"
    rc = sweep.main(["analyse", "--classification", str(classification), "--results", *[str(o) for _, o, _ in swept.values()],
                     "--out", str(result)])
    assert rc == 0
    data = json.loads(result.read_text())
    rows = {r["id"].split("::")[-1]: r for r in data["tests"]}
    control, banded = rows["test_committed_seed_only"], rows["test_banded"]
    assert control["flagged"] and 0 < control["failures"] < 20, control
    assert not banded["flagged"] and banded["failures"] <= 2 and banded["class"] == "statistical", banded
    assert not rows["test_keyword_and_helper"]["flagged"] and not rows["test_param[1]"]["flagged"]
    assert "test_reads_golden" not in rows and data["summary"]["locked"] == 1
    assert data["summary"]["flagged"] == 1
    # a seed built at import is never replaced: listed apart, not counted among the swept tests
    assert [r["id"].split("::")[-1] for r in data["unreached"]] == ["test_module_level_seed"] and "test_module_level_seed" not in rows
    assert data["summary"]["unreached"] == 1 and data["summary"]["tests"] == len(data["tests"])
    # an expected failure is exercised, not skipped
    assert rows["test_expected_failure"]["n"] == 20 and rows["test_expected_failure"]["failures"] == 0


def test_hook_scope(swept):
    """``seed=`` in tests/ and a SeedSequence there are replaced; a package outside tests/ keeps its own seed."""
    import numpy as np

    outside = np.random.default_rng(5).bit_generator.state["state"]["state"]
    for k, (_, _, log) in swept.items():
        seen = dict(line.split(" ", 1) for line in log.read_text().splitlines())
        assert int(seen["keyword"]) == 5 ^ seedsweep.seed_mask(SOURCE, k)
        assert int(seen["outside"]) == outside
        assert int(seen["entropy"]) == 11 ^ seedsweep.seed_mask(SOURCE, k)
        # int(seed) of a swept keyword is not swept a second time (that would restore the committed seed)
        want = np.random.Generator(np.random.PCG64(5 ^ seedsweep.seed_mask(SOURCE, k))).bit_generator.state["state"]["state"]
        assert int(seen["viaint"]) == want


def test_inert_without_a_source_and_ids_unchanged(project):
    """No VV_SEED_SOURCE: nothing replaced (the keyword is its own value), and the plugin refuses --seed-sweep-out."""
    proc, out, log = _run(project, 0, source=None)
    assert "VV_SEED_SOURCE" in proc.stdout + proc.stderr and proc.returncode != 0
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(project)]), "TOY_LOG": str(log)}
    env.pop("VV_SEED_SOURCE", None)
    plugin = [] if "seedsweep" in {e.name for e in importlib.metadata.entry_points(group="pytest11")} \
        else ["-p", "evidence.seedsweep"]
    subprocess.run([sys.executable, "-m", "pytest", *plugin, "tests", "-q", "-p", "no:cacheprovider"], cwd=project, env=env,
                   capture_output=True, text=True, timeout=300)
    seen = dict(line.split(" ", 1) for line in log.read_text().splitlines())
    assert int(seen["keyword"]) == 5 and int(seen["entropy"]) == 11


def test_collect_only_ids_are_the_same_at_offsets_0_1_2(project):
    sets = []
    for k in (0, 1, 2):
        proc, out, _ = _run(project, k, "--collect-only")
        header = json.loads(out.read_text().splitlines()[0])
        sets.append(header["ids"])
    assert sets[0] == sets[1] == sets[2] and len(sets[0]) == 10


# ------------------------------------------------------------------------------------------------ statistics and stages


def test_binomial_and_clopper_pearson_known_values():
    assert sweep.binom_sf(2, 20, 0.01) == pytest.approx(0.01686, abs=1e-4)  # two failures at alpha 0.01: not flagged
    assert sweep.binom_sf(3, 20, 0.01) == pytest.approx(0.00099, abs=2e-4)  # three: flagged
    assert sweep.binom_sf(0, 20, 0.5) == 1.0
    lo, hi = sweep.clopper_pearson(20, 20, 0.95)  # 20 of 20 pass: lower bound 0.8316
    assert lo == pytest.approx(0.8316, abs=1e-3) and hi == 1.0
    lo, hi = sweep.clopper_pearson(0, 10, 0.95)
    assert lo == 0.0 and hi == pytest.approx(0.3085, abs=1e-3)


def test_judge_rules():
    o = lambda failed, n=20: {k: ("failed" if k < failed else "passed") for k in range(n)}
    assert sweep.judge(o(1), "deterministic", None, DESIGN)["flagged"]
    assert not sweep.judge(o(0), "deterministic", None, DESIGN)["flagged"]
    assert not sweep.judge(o(2), "statistical", 0.01, DESIGN)["flagged"]
    assert sweep.judge(o(3), "statistical", 0.01, DESIGN)["flagged"]
    assert not sweep.judge(o(3), "statistical", 0.2, DESIGN)["flagged"]


def _fake(tmp_path, k, ids, failing=(), omit=()):
    lines = [json.dumps({"seedsweep": 1, "source": "s", "offset": k, "ids": ids})]
    for i in ids:
        out = "failed" if i in failing else ("skipped" if i in omit else "passed")
        lines.append(json.dumps({"id": i, "outcome": out, "replaced": 1, "alpha": None}))
    p = tmp_path / f"f{k}.jsonl"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def test_second_stage_and_refusals(tmp_path):
    cls = {"tests/t.py::a": {"class": "deterministic", "alpha": None, "objects": [], "swept": True},
           "tests/t.py::b": {"class": "deterministic", "alpha": None, "objects": [], "swept": True},
           "tests/t.py::c": {"class": "statistical", "alpha": 0.01, "objects": [], "swept": True}}
    (tmp_path / "c.json").write_text(json.dumps({"design": DESIGN, "tests": cls}))
    ids = ["tests/t.py::a", "tests/t.py::b", "tests/t.py::c"]
    files = [_fake(tmp_path, k, ids, failing={"tests/t.py::a"} if k in (3, 9) else {"tests/t.py::c"} if k < 3 else ()) for k in range(20)]
    out, args_out, gh = tmp_path / "s2.json", tmp_path / "s2.txt", tmp_path / "gh.txt"
    assert sweep.main(["second-stage", "--classification", str(tmp_path / "c.json"), "--results", *files, "--out", str(out),
                       "--args-out", str(args_out), "--github-output", str(gh)]) == 0
    assert args_out.read_text().split() == ["tests/t.py::a"]  # b never failed; c failed 3 times: flagged already, and not 1 or 2
    matrix = json.loads(out.read_text())["matrix"]
    offsets = sorted(int(x) for m in matrix for x in m.split())
    assert len(matrix) == DESIGN["extra_jobs"] and offsets == list(range(20, 60))
    # a missing offset and a differing id set are refused
    with pytest.raises(SystemExit, match="missing"):
        sweep.check_runs(sweep.read_results(files[:19]), DESIGN)
    # stage 2 must be complete when it was asked for: a missing offset, or a file that lacks a wanted test, is refused
    stage2 = {"tests": ["tests/t.py::a"]}
    extra = [_fake(tmp_path, k, ids[:1]) for k in range(20, 60)]
    sweep.check_stage2(sweep.read_results(files + extra), stage2, DESIGN)
    with pytest.raises(SystemExit, match="offsets missing"):
        sweep.check_stage2(sweep.read_results(files + extra[:-1]), stage2, DESIGN)
    with pytest.raises(SystemExit, match="did not run"):
        sweep.check_stage2(sweep.read_results(files + extra[:-1] + [_fake(tmp_path, 59, ids[1:])]), stage2, DESIGN)
    bad = files[:19] + [_fake(tmp_path, 19, ids[:2])]
    with pytest.raises(SystemExit, match="id set differs"):
        sweep.check_runs(sweep.read_results(bad), DESIGN)


def test_classify_the_repository_tests():
    cls = sweep.classify(ROOT / "tests", DESIGN)
    assert cls, "no seeded test found in tests/"
    assert not [k for k, v in cls.items() if v["problems"]]
