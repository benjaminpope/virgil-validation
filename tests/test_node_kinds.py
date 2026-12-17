"""scripts/node_kinds.py sorts synthetic snippets by the rules in design/node_kinds.yml (V20)."""

import ast
import pathlib
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import node_kinds as nk  # noqa: E402

pytestmark = pytest.mark.validates("evidence", roots=["self-consistency"], kind="guard")
RULES = yaml.safe_load(open(ROOT / "design" / "node_kinds.yml"))

PREAMBLE = """
import numpy as np
import jax.numpy as jnp
from jax.scipy.ndimage import map_coordinates
import zodiax as zdx

class Component: ...
"""


def kind_of(code, name, *, nested=None):
    """(kind, rule, fired) of ``name`` (or ``nested`` = (class, method)) in PREAMBLE + code."""
    tree = ast.parse(PREAMBLE + code)
    bases = {n.name: {getattr(b, "id", "") for b in n.bases} for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    hit = nk.find_span(tree, [name] if nested is None else list(nested))
    return nk.classify_span(hit[0], hit[1], tree, bases, RULES)


def test_structure_has_no_arithmetic_and_no_library_call():
    # the annotation `int | None` is not arithmetic; a comparison is not arithmetic
    code = "class AliasBand:\n    n: int | None = None\n    def ok(self):\n        return self.n == -1\n"
    assert kind_of(code, "AliasBand")[:2] == ("structure", "structure:no-arithmetic-no-library")


def test_a_numerical_library_call_alone_defeats_structure():
    kind, rule, _ = kind_of("def f(x):\n    return jnp.asarray(x)\n", "f")
    assert (kind, rule) == ("procedure", "procedure:default")
    kind, _, _ = kind_of("def g(x):\n    return map_coordinates(x, x)\n", "g")  # aliased import is resolved
    assert kind == "procedure"


def test_formula_by_source_citation_and_by_table():
    cited = 'def anything(x):\n    """Whatever.\n\n    Source: Born & Wolf (1999), eq. 8.3.\n    """\n    return x * 2\n'
    assert kind_of(cited, "anything")[:2] == ("formula", "formula:source-citation")
    by_name = "def logmeanexp(x):\n    return np.log(np.mean(np.exp(x)))\n"
    assert kind_of(by_name, "logmeanexp")[:2] == ("formula", "formula:standin-table:logmeanexp")
    # a word that merely contains a table word does not match: 'string' is not 'ring'
    assert kind_of("def string_width(x):\n    return x + 1\n", "string_width")[0] == "procedure"


def test_transform_by_subclass_method_and_function():
    code = (
        "class Disk(Component):\n    def f(self, u):\n        return u * 2\n"
        "class Ring(Disk):\n    r: float = 1.0\n"
        "def cvis_blob(u, v):\n    return u * v\n"
        'def render(u):\n    """Complex visibilities of a blob."""\n    return u + 1\n'
    )
    assert kind_of(code, "Disk")[:2] == ("transform", "transform:subclass-of:Component")
    assert kind_of(code, "Ring")[0] == "transform"  # through another class
    assert kind_of(code, "Disk", nested=("Disk", "f"))[1] == "transform:method-of-subclass:Disk"
    assert kind_of(code, "cvis_blob")[1] == "transform:function-name"
    assert kind_of(code, "render")[1] == "transform:function-doc"


def test_procedure_is_everything_else():
    code = "def search_cell(x, y):\n    return np.sum(x) + y\n"
    assert kind_of(code, "search_cell") == ("procedure", "procedure:default", [])


def test_borderline_when_two_rules_fire_and_the_first_in_priority_wins():
    # a Component subclass that cites a source: transform and formula
    code = 'class Cone(Component):\n    """A cone.\n\n    Source: Smith (2001).\n    """\n    def f(self, u):\n        return u * 2\n'
    kind, rule, fired = kind_of(code, "Cone")
    assert (kind, rule, fired) == ("transform", "transform:subclass-of:Component", ["transform", "formula"])
    # a citation with no arithmetic: formula and structure
    kind, _, fired = kind_of('class Table:\n    """Constants.\n\n    Source: Allen (2000).\n    """\n    x = 1.5\n', "Table")
    assert (kind, fired) == ("formula", ["formula", "structure"])


def test_selection_is_virgil_verified_with_mathematics_the_only_strong_root():
    def node(verdict, strong):
        return {"verdict": verdict, "strong": strong}

    model = {"nodes": {
        "virgil.a.X": node("verified", ["mathematics"]),
        "virgil.a.Y": node("verified", ["mathematics", "pmoired"]),
        "virgil.a.Z": node("relies", ["mathematics"]),
        "virgil.a.W": node("verified", []),
        "vv.ref.R": node("verified", ["mathematics"]),
    }}
    assert nk.select_nodes(model, RULES["selection"]) == ["virgil.a.X"]


def test_the_rules_file_is_pinned_and_complete():
    assert len(RULES["tag"]) == 40
    assert RULES["priority"][-1] == "procedure"
    assert set(RULES["priority"]) == {"transform", "formula", "structure", "procedure"}


class _FakeSource:
    """Stands in for nk.Source over two in-memory files."""

    tag = "T"
    FILES = {
        "src/virgil/m.py": "class Base:\n    def grid(self, u):\n        return u\nclass Child(Base):\n    pass\n",
        "src/virgil/_mod.py": "def a():\n    return 1\n",
    }

    def files(self):
        return list(self.FILES)

    def tree(self, path):
        return ast.parse(self.FILES[path]) if path in self.FILES else None

    def git(self, *args):
        return self.FILES[args[1].split(":", 1)[1]]


def test_resolution_finds_inherited_methods_and_whole_modules_and_reports_the_rest():
    src = _FakeSource()
    path, span, _ = nk.resolve(src, "virgil.m.Child.grid", ["src/virgil/m.py"])
    assert (path, span.name) == ("src/virgil/m.py", "grid")
    path, span, _ = nk.resolve(src, "virgil._mod", ["src/virgil/_mod.py"])
    assert isinstance(span, ast.Module) and span.end_lineno == 2
    assert nk.resolve(src, "virgil.m.vanished", ["src/virgil/m.py"]) is None


def test_gauss_newton_is_not_a_gaussian_profile():
    assert kind_of("def gauss_newton_step(x):\n    return x + 1\n", "gauss_newton_step")[0] == "procedure"
    assert kind_of("def gaussian_blob(x):\n    return x + 1\n", "gaussian_blob")[1] == "formula:standin-table:gaussian"


def test_a_listed_base_class_is_a_transform_like_its_children():
    assert kind_of("class Component:\n    def f(self):\n        return 1\n", "Component")[:2] == ("transform", "transform:is-base-class:Component")


def test_module_level_alias_resolves_to_its_target_and_delegation_is_recorded():
    tree = ast.parse("def target(x):\n    return x * 2\nold = deprecated_name('old', target)\n"
                     "def wrap(x):\n    return target(x)\n")
    assert nk.alias_target(tree, "old") == "target"
    span = nk.find_span(tree, ["wrap"])[0]
    assert nk.delegated_calls(span, tree) == ["target"]


def test_numeric_builtins_and_array_methods_defeat_structure_but_list_concatenation_is_not_arithmetic():
    assert kind_of("def f(a, b):\n    return min(a, b)\n", "f")[0] == "procedure"
    assert kind_of("def g(a):\n    return a.sum()\n", "g")[0] == "procedure"
    code = 'class Diagnosis:\n    def __str__(self):\n        lines = ["a"]\n        lines += ["b"]\n        return "\\n".join(lines)\n'
    assert kind_of(code, "Diagnosis")[0] == "structure"


def test_background_only_citations_do_not_make_a_formula():
    doc = 'def f(x):\n    """Thing.\n\n    Source: Smith (2001), ideas only.\n    """\n    return x * 2\n'
    assert kind_of(doc, "f")[0] == "procedure"


def test_closure_phases_that_consume_visibilities_are_not_a_transform():
    code = 'def closure_phases(v):\n    """Calculate closure phases from complex visibilities."""\n    return v * 1\n'
    assert kind_of(code, "closure_phases")[0] == "procedure"


def test_an_inherited_method_is_not_shadowed_by_a_top_level_def_of_the_same_name():
    class Src(_FakeSource):
        FILES = {"src/virgil/m.py": "class Base:\n    def grid(self, u):\n        return u\nclass Child(Base):\n    pass\ndef grid(u):\n    return 0\n"}

    path, span, parents = nk.resolve(Src(), "virgil.m.Child.grid", ["src/virgil/m.py"])
    assert [p.name for p in parents] == ["Child", "Base"]


def test_precedence_is_the_plans_transform_then_formula_then_structure():
    assert RULES["priority"] == ["transform", "formula", "structure", "procedure"]


def test_committed_output_matches_the_rules_file_and_is_self_consistent():
    import hashlib
    import json

    out = json.load(open(ROOT / "trust" / "node_kinds.json"))
    assert out["tag"] == RULES["tag"]
    assert out["rules_sha256"] == hashlib.sha256((ROOT / "design" / "node_kinds.yml").read_bytes()).hexdigest()
    assert out["formula_table"]["stand_in"] is True
    assert out["evidence_matches_tag"] is True
    graph = yaml.safe_load(open(ROOT / "trust" / "graph.yml"))
    assert set(out["nodes"]) | set(out["other_virgil_nodes"]) <= set(graph["nodes"])
    assert out["unresolved"] == []
    assert out["count"] == len(out["nodes"]) == sum(out["counts"].values())
    assert out["borderline"] == sorted(i for i, n in out["nodes"].items() if n["borderline"])
    assert out["unresolved"] == sorted(i for i, n in out["nodes"].items() if not n["resolved"])
    assert all(n["rule"].startswith(n["kind"]) or n["rule"] == "unresolved" for n in out["nodes"].values())


def test_an_inherited_method_keeps_the_named_class_in_its_lineage():
    class Src(_FakeSource):
        FILES = {"src/virgil/m.py": "class Component: ...\nclass Mixin:\n    def f(self):\n        return 1\nclass Child(Mixin, Component): ...\n"}

    _, span, parents = nk.resolve(Src(), "virgil.m.Child.f", ["src/virgil/m.py"])
    assert [p.name for p in parents] == ["Child", "Mixin"]
