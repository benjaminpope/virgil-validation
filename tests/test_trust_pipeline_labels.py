"""How the Trust page words a failing pipeline (scripts/trust_pipeline_words.py), and that its parts table renders."""

import importlib.util
import json
import pathlib
import re
import xml.etree.ElementTree as ET

import pytest
import yaml

pytestmark = pytest.mark.validates("evidence", roots=["standards"], kind="guard")

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("trust", ROOT / "scripts" / "trust.py")
trust = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trust)
import trust_cone  # noqa: E402  (scripts/ is on sys.path once trust.py is loaded)
import trust_flow  # noqa: E402
import trust_pipeline_words as words  # noqa: E402

ROOTS = yaml.safe_load((ROOT / "trust" / "roots.yml").read_text())
NS = "{http://www.w3.org/2000/svg}"

# read_bug has an open finding and read_fail a failing check; "data" and "fit" rely on them, "bridge" is reference code
# that relies on read_bug, and "disk" stands alone.
GRAPH = {
    "nodes": {
        "virgil.oifits.read_bug": {"layer": "data"},
        "virgil.oifits.read_fail": {"layer": "data"},
        "virgil.oidata.data": {"layer": "data", "depends": ["virgil.oifits.read_bug"]},
        "virgil.fitting.fit": {"layer": "inference", "depends": ["virgil.oifits.read_fail"]},
        "virgil.models.disk": {"layer": "models"},
        "bridge": {"layer": "references", "depends": ["virgil.oifits.read_bug"]},
    },
    "pipelines": {
        "own": {"title": "Own check fails", "steps": ["virgil.fitting.fit", "virgil.oidata.data"]},
        "below-fail": {"title": "Failing part below", "steps": ["virgil.fitting.fit"]},
        "via-bug": {"title": "Bug through a reference", "steps": ["virgil.models.disk"]},
        "both": {"title": "Both reasons", "steps": ["virgil.oidata.data", "virgil.fitting.fit"]},
    },
}
LEDGER = [{"id": "F1", "title": "a bug", "objects": ["virgil.oifits.read_bug"], "ruling": "virgil", "status": "open",
           "referee": "maths"}]


def rec(obj, outcome="passed", via=(), test=None):
    return {"test": test or f"tests/test_x.py::test_{obj}", "objects": [obj], "roots": ["mathematics"], "kind": "check",
            "tier": "A", "outcome": outcome, "metrics": {}, "via": list(via), "_commit": None, "_source": "ours",
            "line": 3, "doc": "what it checks"}


RECORDS = [
    rec("virgil.oifits.read_bug"),
    rec("virgil.oifits.read_fail", outcome="failed"),
    rec("virgil.oidata.data"),
    rec("virgil.fitting.fit"),
    rec("virgil.models.disk"),
    rec("bridge"),
    rec("pipeline:own", outcome="failed", test="tests/test_x.py::test_own"),
    rec("pipeline:below-fail"),
    rec("pipeline:via-bug", via=["bridge"]),
    rec("pipeline:both"),
]


@pytest.fixture(scope="module")
def model():
    return trust.build(GRAPH, LEDGER, RECORDS, [{"virgil": {"commit": "abcdef1234"}, "runner": "local", "date": "d"}])


def pipe(model, name):
    return next(p for p in model["pipelines"] if p["id"] == name)


def flow_labels(model):
    """pipeline id -> (the text of its label, line by line; its tooltip; its aria-label), from the drawn figure."""
    html = trust_flow.flow_html(model, ROOTS, "", names=trust)
    svg = ET.fromstring(re.search(r"<svg.*?</svg>", html, re.S).group(0).replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1))
    out = {}
    for g in svg.iter(f"{NS}g"):
        if g.get("data-kind") != "pipe":
            continue
        text = g.find(f"{NS}text")
        lines = [(text.text or "") + "".join(t.text or "" for t in text.findall(f"{NS}tspan") if t.get("dy") is None)]
        lines += [t.text for t in text.findall(f"{NS}tspan") if t.get("dy") is not None]
        out[g.get("data-id")] = (lines, g.find(f"{NS}title").text, g.get("aria-label"))
    return out


def test_every_case_below_is_failing_in_the_model(model):
    assert {p["id"]: p["status"] for p in model["pipelines"]} == dict.fromkeys(("own", "below-fail", "via-bug", "both"), "failing")


def test_a_failing_check_of_its_own_still_reads_disagrees_and_failing(model):
    p = pipe(model, "own")
    assert words.blame(p, model["nodes"]) is None
    card = trust._pipeline_card(p, model["nodes"])
    assert "disagrees" in card and "vt-p-failing" in card and "relies on" not in card
    lines, tip, aria = flow_labels(model)["own"]
    assert len(lines) == 1 and lines[0].endswith("· failing")
    assert tip == aria and tip.endswith("the pipeline is failing.")
    assert "Its end-to-end check fails." in trust_cone.sentence(model, "own")


@pytest.mark.parametrize("name, phrase, part", [
    ("below-fail", words.FAILING, "oifits.read_fail"),
    ("via-bug", words.KNOWN_BUG, "oifits.read_bug (F1)"),
    ("both", words.FAILING, "oifits.read_fail"),  # "both" also relies on the bug: a failing part outranks it
])
def test_a_pipeline_whose_own_checks_pass_says_what_holds_it_back(model, name, phrase, part):
    p = pipe(model, name)
    assert p["failing_checks"] == []
    assert words.blame(p, model["nodes"]) == (phrase, [part])

    card = trust._pipeline_card(p, model["nodes"])
    assert f'<span class="vt-badge">{phrase}</span>' in card and part in card
    assert "vt-p-relies" in card and "vt-p-failing" not in card and "disagrees" not in card

    lines, tip, aria = flow_labels(model)[name]
    assert lines[1:] == [phrase] and "failing ·" not in lines[0] and not lines[0].endswith("failing")
    assert tip == aria and tip.endswith(f"the pipeline {phrase}: {part}.")

    assert f"It {phrase}: {part}." in trust_cone.sentence(model, name)
    assert "Its end-to-end check fails." not in trust_cone.sentence(model, name)
    assert trust_cone.embed(model, ROOTS)["pipelines"][name]["said"] == phrase
    assert phrase in trust._chain(p, model["nodes"])  # with no headline, the chain says it too


def test_the_bug_is_only_reached_through_the_reference(model):
    p = pipe(model, "via-bug")
    assert p["steps"] == ["virgil.models.disk"] and model["nodes"]["virgil.models.disk"]["verdict"] == "verified"
    assert "bridge" in p["unverified"]


def test_with_neither_reason_in_the_model_the_wording_is_neutral():
    p = {"id": "p", "title": "P", "data": "real", "dataset": None, "reference": None, "url": None, "page": None,
         "headline": None, "status": "failing", "steps": ["a"], "unverified": [], "failing_checks": [], "checks": []}
    nodes = {"a": {"id": "a", "label": "a", "verdict": "verified", "because": []}}
    assert words.blame(p, nodes) == (words.NEUTRAL, [])
    card = trust._pipeline_card(p, nodes)
    assert words.NEUTRAL in card and "disagrees" not in card and "vt-card-why" not in card
    assert trust_cone._pipeline_state(p, nodes) == f"It is {words.NEUTRAL}."


def test_a_pipeline_that_is_not_failing_is_left_alone(model):
    p = {**pipe(model, "via-bug"), "status": "passes"}
    assert words.blame(p, model["nodes"]) is None
    assert "agrees (some steps not yet verified)" in trust._pipeline_card(p, model["nodes"])


def test_the_cone_panel_script_shows_the_words_and_not_the_status():
    script = (ROOT / "docs" / "assets" / "trust.js").read_text()
    assert "C.pipelines[k].said" in script and "esc(p.said)" in script
    assert "C.pipelines[k].status" not in script and "esc(p.status)" not in script


@pytest.mark.parametrize("steps", [[15] * 6, [15, 27, 27, 27, 15, 27]])
def test_labels_with_a_second_line_are_given_room_for_it(steps):
    centres = [100, 104, 108, 112, 116, 120]
    at = trust_flow._spread(centres, steps)
    assert all(b - a >= s - 1e-9 for a, b, s in zip(at, at[1:], steps))
    assert json.dumps(at)  # plain numbers
    if len(set(steps)) == 1:
        assert at == trust_flow._spread(centres)


def test_the_parts_table_is_wrapped_so_that_it_renders(model):
    page = trust.render(model)
    block = re.search(r"<details([^>]*)><summary>Table of every part, its verdict and evidence</summary>\n\n(.*?)\n</details>\n",
                      page, re.S)
    assert block, "the parts table needs a blank line after its summary"
    assert 'markdown="1"' in block.group(1)  # without it md_in_html leaves the pipes and backticks as they are
    assert re.search(r"^\|.*\|\n\|[-| :]+\|\n\|", block.group(2), re.M)
    assert page.index("Evidence: ") > block.end() - 1
