"""The Trust page's flow from roots to pipelines (scripts/trust_flow.py) on a small, made-up model."""

import collections
import importlib.util
import json
import pathlib
import re
import xml.etree.ElementTree as ET

import pytest

pytestmark = pytest.mark.validates("evidence", roots=["standards"], kind="guard")

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("trust", ROOT / "scripts" / "trust.py")
trust = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trust)
import trust_cone  # noqa: E402  (scripts/ is on sys.path once trust.py is loaded)
import trust_flow as tf  # noqa: E402
import trust_skyline  # noqa: E402


def node(name, layer, depth, strong=(), depends=()):
    return {"id": name, "label": name, "layer": layer, "verdict": "verified", "depth": depth,
            "strong": list(strong), "weak": ["self-consistency"], "depends": list(depends)}


NODES = [
    node("read", "data", 0, ["standards", "pmoired"]),
    node("OIData", "data", 1, ["standards"], ["read"]),
    node("Disk", "models", 0, ["mathematics", "frank", "frap"]),
    node("Ring", "models", 0),
    node("Binary", "models", 1, ["mathematics", "standards"], ["Disk"]),
    node("prior", "priors", 0, ["statistics"]),
    node("loglike", "likelihood", 2, ["mathematics"], ["Binary", "OIData"]),
    node("fit", "inference", 3, ["mathematics", "statistics", "pmoired"], ["loglike", "prior"]),
    node("orbit", "orbits", 3, ["literature"], ["loglike"]),
    node("image", "imaging", 3, ["golden", "mathematics"], ["loglike"]),
    node("lone", "imaging", 0, ["mathematics"]),
    node("pmoired.fit", "references", 0, ["literature"]),
]
MODEL = {
    "nodes": {n["id"]: n for n in NODES},
    "pipelines": [
        {"id": "fit-pipe", "title": "A long title for the fit", "status": "validated", "page": None, "steps": ["read", "fit"]},
        {"id": "orbit-pipe", "title": "Orbits", "status": "running", "page": "orbits/", "steps": ["orbit"]},
        {"id": "lone-pipe", "title": "Just the lone part", "status": "planned", "page": None, "steps": ["lone", "gone"]},
    ],
}
ROOTS = {
    "classes": {"mathematics": {"name": "Mathematics"}, "statistics": {"name": "Statistics"},
                "standards": {"name": "Standards"}, "other-peoples-code": {"name": "Other people's code"},
                "published-results": {"name": "Published results"}, "golden-values": {"name": "Golden values"},
                "self-consistency": {"name": "Self-consistency"}},
    "roots": [{"id": "mathematics", "class": "mathematics"}, {"id": "standards", "class": "standards"},
              {"id": "statistics", "class": "statistics"},
              {"id": "pmoired", "class": "other-peoples-code"}, {"id": "frank", "class": "other-peoples-code"},
              {"id": "frap", "class": "other-peoples-code", "counts_as": "frank"},
              {"id": "literature", "class": "published-results"}, {"id": "golden", "class": "golden-values"},
              {"id": "self-consistency", "class": "self-consistency"}],
}


def data(model=MODEL, roots=ROOTS):
    return tf.flow_data(model, roots, alias=trust.ROOT_ALIAS, cone=trust_cone.cone)


def html_of(model=MODEL, roots=ROOTS):
    return tf.flow_html(model, roots, "../", names=trust)


def test_layers_follow_the_pipeline_and_leave_out_references():
    assert data()["layers"] == ["data", "models", "priors", "likelihood", "inference", "orbits", "imaging"]
    assert data()["dropped"]["layers"] == ["references"]


def test_left_bands_are_the_foundation_counts():
    d = data()
    found = trust_skyline.foundation_counts(MODEL, ROOTS, trust.ROOT_ALIAS)
    for c in d["classes"]:
        assert d["left"][c["id"]] == {layer: n for layer, n in found[c["id"]].items() if layer in d["layers"]}
    assert {c["id"] for c in d["classes"]} == {"mathematics", "statistics", "standards", "other-peoples-code", "published-results", "golden-values"}


def test_a_class_with_no_part_in_the_layers_shown_is_left_out_and_the_weak_class_never_appears():
    only_refs = {**MODEL["nodes"], "pmoired.fit": {**NODES[-1], "strong": ["literature", "golden"]}}
    d = data({**MODEL, "nodes": {k: v for k, v in only_refs.items() if k != "image"}})
    ids = [c["id"] for c in d["classes"]]
    assert "golden-values" not in ids and "golden-values" in d["dropped"]["classes"]
    assert "self-consistency" not in ids and "self-consistency" in d["dropped"]["weak"]


def test_aliases_are_folded_before_counting():
    d = data()
    assert d["left"]["other-peoples-code"]["models"] == 1  # Disk's frank and frap are one root
    assert d["left"]["golden-values"] == {"imaging": 1}


def test_right_bands_are_the_cone_sizes():
    d = data()
    for p in d["pipelines"]:
        members = trust_cone.cone(MODEL, p["id"])["nodes"]
        assert p["n"] == len(members)
        per_layer = collections.Counter(MODEL["nodes"][k]["layer"] for k in members)
        assert {layer: d["right"][layer][p["id"]] for layer in d["layers"] if p["id"] in d["right"].get(layer, {})} == dict(per_layer)
        assert sum(d["right"][layer].get(p["id"], 0) for layer in d["layers"]) == p["n"]  # no cone part sits in a dropped layer here


def test_exact_tracing_matches_a_direct_count():
    d = data()
    cls_of = {r["id"]: r["class"] for r in ROOTS["roots"]}
    want = collections.defaultdict(int)
    for p in MODEL["pipelines"]:
        for k in trust_cone.cone(MODEL, p["id"])["nodes"]:
            n = MODEL["nodes"][k]
            for c in {cls_of[trust.ROOT_ALIAS.get(r, r)] for r in n["strong"]}:
                want[(c, n["layer"], p["id"])] += 1
    got = {(c, layer, p): n for c, per in d["sub"].items() for layer, pp in per.items() for p, n in pp.items()}
    assert got == dict(want)


def test_a_subset_band_never_exceeds_the_band_it_sits_in():
    d = data()
    for c, per in d["sub"].items():
        for layer, pp in per.items():
            for p, n in pp.items():
                assert 0 < n <= min(d["left"][c][layer], d["right"][layer][p])
    for layer in d["layers"]:
        for p in d["pipelines"]:
            drawn = [d["sub"].get(c["id"], {}).get(layer, {}).get(p["id"], 0) for c in d["classes"]]
            assert max(drawn) <= d["right"].get(layer, {}).get(p["id"], 0)


def test_the_two_halves_need_not_add_up():
    d = data()
    left_total = sum(sum(v.values()) for v in d["left"].values())
    right_total = sum(sum(v.values()) for v in d["right"].values())
    assert left_total != right_total
    assert d["parts"]["models"] == 3 and sum(d["left"][c["id"]].get("models", 0) for c in d["classes"]) == 4  # Binary is on two kinds of root, Disk on two, Ring on none


def test_ordering_is_deterministic_and_follows_the_barycentre():
    a, b = data(), data()
    assert [c["id"] for c in a["classes"]] == [c["id"] for c in b["classes"]]
    assert [p["id"] for p in a["pipelines"]] == [p["id"] for p in b["pipelines"]]
    assert html_of() == html_of()
    layers = a["layers"]

    def centre(weights):
        return sum(layers.index(layer) * w for layer, w in weights.items()) / sum(weights.values())

    cs = [centre(a["left"][c["id"]]) for c in a["classes"]]
    assert cs == sorted(cs)
    ps = [centre({layer: a["right"][layer][p["id"]] for layer in layers if p["id"] in a["right"].get(layer, {})}) for p in a["pipelines"]]
    assert ps == sorted(ps)


def test_the_order_does_not_depend_on_dict_order_of_the_model():
    flipped = {**MODEL, "nodes": dict(reversed(list(MODEL["nodes"].items())))}
    assert [c["id"] for c in data(flipped)["classes"]] == [c["id"] for c in data()["classes"]]


def test_geometry_keeps_every_band_inside_its_nodes():
    d = data()
    g = tf.layout(d)
    for (c, layer), b in g["left"].items():
        y, h = g["classes"][c]
        assert y - 1e-6 <= b["y0"] and b["y0"] + b["t"] <= y + h + 1e-6
        y, h = g["layers"][layer]
        assert y - 1e-6 <= b["y1"] and b["y1"] + b["t"] <= y + h + 1e-6
    for (layer, p), b in g["right"].items():
        y, h = g["layers"][layer]
        assert y - 1e-6 <= b["y0"] and b["y0"] + b["t"] <= y + h + 1e-6
        y, h = g["pipes"][p]
        assert y - 1e-6 <= b["y1"] and b["y1"] + b["t"] <= y + h + 1e-6
    assert all(b["t"] >= tf.MIN_BAND for b in [*g["left"].values(), *g["right"].values()])
    kl, kr = tf.scales(d)
    for layer in d["layers"]:  # a layer node is one bar, as tall as the larger of its two band sums
        lsum = sum(b["t"] for (c, ly), b in g["left"].items() if ly == layer)
        rsum = sum(b["t"] for (ly, p), b in g["right"].items() if ly == layer)
        assert g["layers"][layer][1] == pytest.approx(max(lsum, rsum))


def test_the_figure_parses_and_draws_what_the_data_says():
    out = html_of()
    assert "\n\n" not in out and not out.startswith("\n")
    tree = ET.fromstring(out)
    bands = [e for e in tree.iter() if e.tag.endswith("path") and "bd" in (e.get("class") or "").split()]
    d = data()
    assert len(bands) == sum(len(v) for v in d["left"].values()) + sum(len(v) for v in d["right"].values())
    nodes = [e for e in tree.iter() if (e.get("class") or "") == "nd"]
    assert len(nodes) == len(d["classes"]) + len(d["layers"]) + len(d["pipelines"])
    assert all(e.get("aria-label") for e in nodes)
    svg = next(e for e in tree.iter() if e.tag.endswith("svg"))
    height = float(svg.get("viewBox").split()[3])
    for r in tree.iter():
        if r.tag.endswith("rect"):
            assert 0 <= float(r.get("y")) and float(r.get("y")) + float(r.get("height")) <= height


def test_the_embedded_data_carries_the_exact_tracing_table_and_loads():
    out = html_of()
    m = re.search(r'<script type="application/json" id="vt-flow-data">(.*?)</script>', out, re.S)
    emb = json.loads(m.group(1).replace("<\\/", "</"))
    assert emb["sub"] == data()["sub"]
    assert emb["k"] == list(tf.scales(data()))
    assert set(emb["pipe"]) == {p["id"] for p in MODEL["pipelines"]}


def test_words_follow_the_page_rules_and_say_what_is_left_out():
    out = html_of()
    assert "independently verified" not in out.lower() and "corroborated" not in out.lower()
    assert "kind of root" in out.lower() or "kinds of root" in out.lower()
    assert "the references layer (feeds no pipeline)" in out
    assert "the weak self-consistency root (never counts)" in out
    assert "Band widths count parts." in out and "the two halves don't add to the same total" in out.replace("&#x27;", "'")
    assert "pale" not in out.lower().split("<script")[0].replace("opacity", "")  # no sentence about a pale bar any more


def test_a_dropped_kind_of_root_is_named_from_the_registry_and_colours_follow_its_order():
    roots = {**ROOTS, "classes": {**ROOTS["classes"], "golden-values": {"name": "Recorded reference values"}}}
    only_refs = {**MODEL["nodes"], "pmoired.fit": {**NODES[-1], "strong": ["literature", "golden"]}}
    out = html_of({**MODEL, "nodes": {k: v for k, v in only_refs.items() if k != "image"}}, roots)
    assert "recorded reference values (no part in these layers is checked against it)" in out
    assert "golden" not in out.lower().replace("golden-values", "")  # nothing hard-codes the old name
    palette = tf.class_colours(roots)
    assert palette["mathematics"] == tf.PALETTE[0] and "self-consistency" not in palette
    renamed = tf.class_colours({"classes": {"mathematics": {}, "recorded-values": {}}})
    assert renamed["recorded-values"] == tf.PALETTE[1]


def test_a_layer_node_is_one_neutral_bar():
    tree = ET.fromstring(html_of())
    for g in tree.iter():
        if g.get("data-kind") == "layer":
            assert len([r for r in g if r.tag.endswith("rect")]) == 1


def test_tooltips_use_the_wording_asked_for():
    out = html_of()
    assert "2 parts of models rest on mathematics" in out
    assert "2 parts of data are in the cone of Fit pipe" in out  # read, and OIData through the likelihood
    assert "1 part of imaging is in the cone of Lone pipe" in out


def test_a_pipeline_with_no_short_name_falls_back_to_its_id():
    assert tf.short_name({"id": "binary-orbits"}) == "Binary orbits"
    assert tf.short_name({"id": "new-thing-here"}) == "New thing here"


def test_no_pipelines_draws_a_note_not_a_figure():
    out = tf.flow_html({**MODEL, "pipelines": []}, ROOTS, names=trust)
    assert "<svg" not in out and "No pipelines" in out


def test_a_layer_tooltip_says_which_way_its_sums_differ_from_its_parts():
    out = html_of().replace("&#x27;", "'")
    # imaging has 2 parts: mathematics 2 + golden 1 on the left (one counted twice); only `lone` is in a cone on the right
    assert ("imaging: 2 parts. The bands on the left add up to 3: 1 extra count for parts in several bands. "
            "The bands on the right add up to 1: 1 part is in no pipeline's cone.") in out
    # nothing left out and nothing counted twice: no sentence about the sums
    d = data()
    toy = {"parts": {"x": 3}, "left_out": {"x": 0}, "in_cone": {"x": 2}}
    assert tf._why_sums(toy, "x", 3, 2) == " The bands on the right add up to 2: 1 part is in no pipeline's cone."
    assert tf._why_sums(toy, "x", 4, 5) == (" The bands on the left add up to 4: 1 extra count for parts in several bands."
                                            " The bands on the right add up to 5: 1 part is in no pipeline's cone; 3 extra counts for parts in several bands.")
    assert tf._why_sums(toy, "x", 3, 3) == " The bands on the right add up to 3: 1 part is in no pipeline's cone; 1 extra count for parts in several bands."
    assert tf._why_sums({**toy, "in_cone": {"x": 3}}, "x", 3, 3) == ""


def test_one_part_rests_not_rest():
    assert tf._sentence_left(1, "priors", "Statistics") == "1 part of priors rests on statistics"
    assert tf._sentence_left(2, "priors", "Statistics") == "2 parts of priors rest on statistics"
    out = html_of()
    assert "1 part of priors rests on statistics" in out and "Standards: 1 part rests on it" not in out.replace("Standards: 3", "")


def test_the_references_layer_is_drawn_when_a_cone_reaches_it_and_the_counts_stay_consistent():
    model = {**MODEL, "pipelines": [*MODEL["pipelines"], {"id": "ref-pipe", "title": "Reads a reference", "status": "planned", "page": None, "steps": ["pmoired.fit"]}]}
    d = data(model)
    assert "references" in d["layers"] and d["dropped"]["layers"] == []
    for c, per in d["sub"].items():
        for layer, pp in per.items():
            assert layer in d["layers"]
            for p, n in pp.items():
                assert n <= min(d["left"][c][layer], d["right"][layer][p])
    for p in d["pipelines"]:
        assert p["n"] == sum(d["right"][layer].get(p["id"], 0) for layer in d["layers"])
    assert "feeds no pipeline" not in html_of(model)


def test_the_right_scale_survives_no_counted_part_on_the_left_and_a_pipeline_never_has_a_zero_height_bar():
    assert tf.scales({"left": {}, "right": {"data": {"p": 3}}}) == (tf.PX_PER_PART, tf.PX_PER_PART)
    model = {**MODEL, "pipelines": [*MODEL["pipelines"], {"id": "empty-pipe", "title": "Nothing resolved", "status": "planned", "page": None, "steps": ["gone"]}]}
    d = data(model)
    g = tf.layout(d)
    assert all(h >= tf.MIN_BAND for _, h in g["pipes"].values())


def test_crowded_labels_move_as_a_block_and_leave_the_others_where_they_are():
    s = tf.LABEL_STEP
    assert tf._spread([10, 12, 100]) == [pytest.approx((10 + 12 - s) / 2), pytest.approx((10 + 12 - s) / 2 + s), 100]
    assert tf._spread([0, 100, 101]) == [0, pytest.approx((100 + 101 - s) / 2), pytest.approx((100 + 101 - s) / 2 + s)]
    assert tf._spread([5, 50, 90]) == [5, 50, 90] and tf._spread([]) == []
    out = tf._spread([0, 1, 2, 3, 200])
    assert all(b - a >= s - 1e-9 for a, b in zip(out, out[1:])) and out[-1] == 200
