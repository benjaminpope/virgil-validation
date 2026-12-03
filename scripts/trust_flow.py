"""From roots to pipelines: the Trust page's flow diagram, kinds of root → layers → pipelines.

``flow_html(model, roots, base, names=...)`` turns the model that ``scripts/trust.py`` writes to ``docs/assets/trust.json``
and the parsed ``trust/roots.yml`` into one HTML string: an inline SVG (it renders with no JavaScript), the same counts
as a table, and a JSON block that ``docs/assets/trust_flow.js`` reads to light a selection. The unit is always parts.

Three columns, left to right:

1. **Kinds of root**: the classes of ``trust/roots.yml`` that count (the weak self-consistency class never does), as
   ``trust_skyline.foundation_counts`` tallies them. A class that rests no part in the layers below is left out.
2. **Layers**, in pipeline order (data first). The references layer feeds no pipeline cone and is left out.
3. **Pipelines**, in ``model["pipelines"]``, each with the number of parts in its cone (``trust_cone.cone``).

A band on the left is the parts of one layer with a counted check against one kind of root. A band on the right is the
parts of one layer in one pipeline's cone, in one neutral colour (not split by kind of root, which is what made the print
version busy). A part can rest on several kinds of root and lie in several cones, so the two halves do not add up to the
same thing and each half has its own bands and its own scale (``scales``: within a half a part is the same width in every band), a
layer node's dark part is as tall as the layer has parts, and the lighter part below it is only room for bands that add
up to more than that. The tooltip of a layer says so in numbers.

Exact tracing: ``sub[class][layer][pipeline]`` is the number of parts of that layer that rest on that kind of root and are in
that pipeline's cone. Lighting a kind of root draws these on the right half; lighting a pipeline draws them on the
left half. They are counted here and embedded; the script only draws them.

Classes and pipelines are ordered by the barycentre of their bands against the fixed layer order, with ties
broken by the order in the input, so the same data always gives the same figure.
"""

import collections
import html
import json

import trust_skyline

# Okabe–Ito, so that the figure reads for most colour-vision types and on light and dark; the label beside each node says the same.
CLASS_COLOURS = {
    "mathematics": "#0072B2", "statistics": "#E69F00", "standards": "#009E73", "other-peoples-code": "#D55E00",
    "published-results": "#CC79A7", "golden-values": "#56B4E9", "unlisted": "#8a8a8a",
}
# pipeline id -> the short name the figure uses (the model carries only the long title, shown in the tooltip)
SHORT_NAMES = {
    "synthetic-vlti-fit": "Simulated VLTI fit", "dlux-masking-fit": "dLux masking fit",
    "pmoired-identical-fits": "PMOIRED identical fits", "rml-imaging": "RML imaging",
    "contest-imaging": "Imaging contests", "binary-orbits": "Binary orbits",
    "orbitize-posterior": "orbitize! posterior", "alma-imlup": "ALMA IM Lup",
    "m87-closure-invariants": "M87* closure invariants",
}
# the layers in the order a pipeline walks them: data in, orbits and images out. ``references`` feeds no cone and is left out.
FLOW_LAYERS = ["data", "models", "priors", "likelihood", "inference", "orbits", "imaging"]
STATUS_WORDS = {"validated": "", "passes": "", "running": "running", "not run": "not run", "planned": "planned", "failing": "failing"}

# geometry, in SVG units
WIDTH = 1040
NODE_W = 12
CLASS_X, LAYER_X, PIPE_X = 222, 520, 806
TOP, BOTTOM = 66, 20  # room for the column headings; for the caption line inside the figure
GAP_LAYER, GAP_NODE = 22, 12
PX_PER_PART = 0.62  # width of a part in the bands on the left; the right half is scaled to match its height (``_scales``)
RIGHT_FILL = 0.8  # the pipeline column is this fraction of the height of the column of kinds of root
MIN_BAND = 1.6  # thinnest band that is still seen
LABEL_STEP = 15  # least distance between two labels in a column


def _e(text):
    return html.escape(str(text), quote=True)


def short_name(pipeline):
    return SHORT_NAMES.get(pipeline["id"]) or pipeline["id"].replace("-", " ").capitalize()


def plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def flow_data(model, roots, *, alias, cone):
    """Every count the figure shows, as plain data.

    ``alias`` is ``trust.ROOT_ALIAS`` and ``cone`` the function of
    ``trust_cone.cone(model, id)``. Returns a dict with

    * ``layers``, ``classes`` (``{"id", "name"}``) and ``pipelines`` (``{"id", "title", "short", "status", "page", "n"}``),
      each in the order drawn (layers in pipeline order; the others by barycentre);
    * ``parts[layer]``: how many parts the layer has;
    * ``left[class][layer]``: parts of the layer with a counted check against that kind of root
      (``trust_skyline.foundation_counts``, restricted to the layers shown);
    * ``right[layer][pipeline]``: parts of the layer in the pipeline's cone;
    * ``sub[class][layer][pipeline]``: parts of the layer that rest on that kind of root *and* are in the pipeline's cone;
    * ``left_out``: parts of the layers shown with no counted kind of root; ``dropped``: what the figure leaves out.
    """
    nodes = model["nodes"]
    present = {n["layer"] for n in nodes.values()}
    layers = [layer for layer in FLOW_LAYERS if layer in present]
    layers += sorted(present - set(layers) - {"references"})  # a layer added later is drawn after the others
    names = {c: v.get("name", c) for c, v in roots.get("classes", {}).items()} | {"unlisted": "Root not in the registry"}
    cls_of = trust_skyline.node_classes(model, roots, alias)
    found = trust_skyline.foundation_counts(model, roots, alias)
    class_ids = [c for c in roots.get("classes", {}) if c not in trust_skyline.WEAK_CLASSES] + (["unlisted"] if "unlisted" in found else [])
    left = {c: {layer: found.get(c, {}).get(layer, 0) for layer in layers if found.get(c, {}).get(layer, 0)} for c in class_ids}
    kept = [c for c in class_ids if left[c]]
    left = {c: left[c] for c in kept}
    dropped_classes = [c for c in class_ids if c not in kept]

    pipelines = [p for p in model.get("pipelines", []) if p["id"] not in nodes]
    right, sub = collections.defaultdict(dict), collections.defaultdict(lambda: collections.defaultdict(dict))
    sizes = {}
    for p in pipelines:
        members = list(cone(model, p["id"])["nodes"])
        sizes[p["id"]] = len(members)
        per_layer = collections.Counter(nodes[k]["layer"] for k in members)
        for layer in layers:
            if per_layer[layer]:
                right[layer][p["id"]] = per_layer[layer]
        for k in members:
            layer = nodes[k]["layer"]
            for c in cls_of[k] & set(kept):
                sub[c][layer][p["id"]] = sub[c][layer].get(p["id"], 0) + 1

    def barycentre(weights, i):
        total = sum(weights.values())
        return (sum(layers.index(layer) * w for layer, w in weights.items()) / total if total else len(layers), i)

    order_c = sorted(range(len(kept)), key=lambda i: barycentre(left[kept[i]], i))
    by_pipe = {p["id"]: {layer: right[layer][p["id"]] for layer in layers if p["id"] in right[layer]} for p in pipelines}
    order_p = sorted(range(len(pipelines)), key=lambda i: barycentre(by_pipe[pipelines[i]["id"]], i))
    return {
        "layers": layers,
        "classes": [{"id": kept[i], "name": names[kept[i]]} for i in order_c],
        "pipelines": [{"id": pipelines[i]["id"], "title": pipelines[i]["title"], "short": short_name(pipelines[i]),
                       "status": pipelines[i].get("status", ""), "page": pipelines[i].get("page"), "n": sizes[pipelines[i]["id"]]}
                      for i in order_p],
        "parts": {layer: sum(1 for n in nodes.values() if n["layer"] == layer) for layer in layers},
        "left": left,
        "right": {layer: dict(v) for layer, v in right.items()},
        "sub": {c: {layer: dict(v) for layer, v in per.items()} for c, per in sub.items()},
        "left_out": {layer: sum(1 for k, n in nodes.items() if n["layer"] == layer and not (cls_of[k] & set(kept))) for layer in layers},
        "dropped": {"layers": sorted(present - set(layers)), "classes": dropped_classes,
                    "weak": sorted(trust_skyline.WEAK_CLASSES)},
    }


def scales(d):
    """(left, right): pixels per part in the bands of each half. The cones overlap, so the right half holds far fewer
    parts than the left; each half is scaled on its own so that its bands are as easy to read as the other's."""
    left = sum(sum(per.values()) for per in d["left"].values())
    right = sum(sum(per.values()) for per in d["right"].values())
    return PX_PER_PART, (PX_PER_PART * RIGHT_FILL * left / right if right else PX_PER_PART)


def _thick(count, k=PX_PER_PART):
    return max(count * k, MIN_BAND) if count else 0.0


def layout(d):
    """Where everything goes: node boxes and the two ends of every band. Pure arithmetic on ``flow_data``'s result."""
    layers, classes, pipes = d["layers"], [c["id"] for c in d["classes"]], [p["id"] for p in d["pipelines"]]
    kl, kr = scales(d)
    # layer nodes: the dark part is the layer's parts; the room for bands is the larger of the two sides
    lsum = {layer: sum(_thick(d["left"][c].get(layer, 0)) for c in classes) for layer in layers}
    rsum = {layer: sum(_thick(d["right"].get(layer, {}).get(p, 0), kr) for p in pipes) for layer in layers}
    core = {layer: d["parts"][layer] * kl for layer in layers}
    full = {layer: max(core[layer], lsum[layer], rsum[layer]) for layer in layers}
    height = sum(full.values()) + GAP_LAYER * max(len(layers) - 1, 0)

    csum = {c: sum(_thick(n) for n in d["left"][c].values()) for c in classes}
    psum = {p: sum(_thick(d["right"].get(layer, {}).get(p, 0), kr) for layer in layers) for p in pipes}
    col_h = {"class": sum(csum.values()) + GAP_NODE * max(len(classes) - 1, 0),
             "layer": height, "pipe": sum(psum.values()) + GAP_NODE * max(len(pipes) - 1, 0)}
    tallest = max(col_h.values())

    def stack(ids, sizes, gap, column):
        y, out = TOP + (tallest - col_h[column]) / 2, {}
        for i in ids:
            out[i] = (y, sizes[i])
            y += sizes[i] + gap
        return out

    node_c = stack(classes, csum, GAP_NODE, "class")
    node_l = stack(layers, full, GAP_LAYER, "layer")
    node_p = stack(pipes, psum, GAP_NODE, "pipe")

    bands_l, off_c, off_l = {}, {c: 0.0 for c in classes}, {layer: 0.0 for layer in layers}
    for c in classes:  # at a class node the bands run in layer order; at a layer node, in class order
        for layer in layers:
            n = d["left"][c].get(layer, 0)
            if n:
                bands_l[(c, layer)] = {"n": n, "t": _thick(n), "y0": node_c[c][0] + off_c[c]}
                off_c[c] += _thick(n)
    for layer in layers:
        for c in classes:
            if (c, layer) in bands_l:
                bands_l[(c, layer)]["y1"] = node_l[layer][0] + off_l[layer]
                off_l[layer] += bands_l[(c, layer)]["t"]
    bands_r, off_l, off_p = {}, {layer: 0.0 for layer in layers}, {p: 0.0 for p in pipes}
    for layer in layers:
        for p in pipes:
            n = d["right"].get(layer, {}).get(p, 0)
            if n:
                bands_r[(layer, p)] = {"n": n, "t": _thick(n, kr), "y0": node_l[layer][0] + off_l[layer]}
                off_l[layer] += _thick(n, kr)
    for p in pipes:
        for layer in layers:
            if (layer, p) in bands_r:
                bands_r[(layer, p)]["y1"] = node_p[p][0] + off_p[p]
                off_p[p] += bands_r[(layer, p)]["t"]
    return {"classes": node_c, "layers": node_l, "pipes": node_p, "core": core, "left": bands_l, "right": bands_r,
            "height": TOP + tallest + BOTTOM}


def ribbon(x0, y0, x1, y1, t):
    """A band of thickness ``t`` leaving (x0, y0 .. y0+t) and arriving at (x1, y1 .. y1+t) with level ends.
    ``docs/assets/trust_flow.js`` draws the exact-tracing overlays with the same formula."""
    xm = (x0 + x1) / 2
    f = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")
    return (f"M{f(x0)},{f(y0)}C{f(xm)},{f(y0)} {f(xm)},{f(y1)} {f(x1)},{f(y1)}"
            f"L{f(x1)},{f(y1 + t)}C{f(xm)},{f(y1 + t)} {f(xm)},{f(y0 + t)} {f(x0)},{f(y0 + t)}Z")


def _spread(centres):
    """Label heights: each at its node's middle, pushed down to keep ``LABEL_STEP`` apart, then pulled back as a group."""
    out, last = [], -1e9
    for y in centres:
        y = max(y, last + LABEL_STEP)
        out.append(y)
        last = y
    if out:
        shift = max(0.0, (out[-1] - centres[-1]) / 2) if len(out) > 1 else 0.0
        out = [y - shift for y in out]
    return out


def _sentence_left(n, layer, name):
    return f"{plural(n, 'part')} of {layer} rest on {name.lower()}"


def _sentence_right(n, layer, pipeline):
    return f"{plural(n, 'part')} of {layer} {'is' if n == 1 else 'are'} in the cone of {pipeline}"


def flow_html(model, roots, base="", *, names, cone=None):
    """The figure, its table and its data as one HTML string (no blank lines, so Markdown keeps it as one block).

    ``names`` is the object that holds ``ROOT_ALIAS`` (``trust_render`` passes itself; tests pass
    ``trust``). ``cone`` defaults to ``trust_cone.cone``.
    """
    if cone is None:
        import trust_cone

        cone = trust_cone.cone
    nodes = model["nodes"]
    if not nodes or not model.get("pipelines"):
        return '<div class="vt-flow"><p class="vt-muted">No pipelines to draw.</p></div>'
    d = flow_data(model, roots, alias=names.ROOT_ALIAS, cone=cone)
    g = layout(d)
    colour = {c["id"]: CLASS_COLOURS.get(c["id"], "#8a8a8a") for c in d["classes"]}
    cname = {c["id"]: c["name"] for c in d["classes"]}
    short = {p["id"]: p["short"] for p in d["pipelines"]}
    xc1, xl0, xl1, xp0 = CLASS_X + NODE_W, LAYER_X, LAYER_X + NODE_W, PIPE_X
    out = []

    # headings
    for x, anchor, text in ((CLASS_X, "end", "Kind of root"), (LAYER_X + NODE_W / 2, "middle", "Layer"), (PIPE_X + NODE_W, "start", "Pipeline")):
        out.append(f'<text x="{x}" y="18" text-anchor="{anchor}" font-size="12" font-weight="500" fill="currentColor">{text}</text>')
    for x, anchor, text in ((CLASS_X, "end", "parts resting on it"), (LAYER_X + NODE_W / 2, "middle", "parts in the layer"),
                            (PIPE_X + NODE_W, "start", "parts in its cone")):
        out.append(f'<text x="{x}" y="32" text-anchor="{anchor}" font-size="10" class="mut" fill="currentColor">{text}</text>')

    # bands: left half coloured by kind of root, right half one neutral colour; data-y holds the ends for the overlays
    out.append('<g class="bands">')
    for (c, layer), b in g["left"].items():
        tip = _sentence_left(b["n"], layer, cname[c])
        out.append(f'<path class="bd bl" data-c="{_e(c)}" data-l="{_e(layer)}" data-n="{b["n"]}" data-y="{b["y0"]:.1f} {b["y1"]:.1f} {b["t"]:.2f}" '
                   f'fill="{colour[c]}" d="{ribbon(xc1, b["y0"], xl0, b["y1"], b["t"])}"><title>{_e(tip)}</title></path>')
    for (layer, p), b in g["right"].items():
        tip = _sentence_right(b["n"], layer, short[p])
        out.append(f'<path class="bd br" data-l="{_e(layer)}" data-p="{_e(p)}" data-n="{b["n"]}" data-y="{b["y0"]:.1f} {b["y1"]:.1f} {b["t"]:.2f}" '
                   f'fill="currentColor" d="{ribbon(xl1, b["y0"], xp0, b["y1"], b["t"])}"><title>{_e(tip)}</title></path>')
    out.append('</g><g class="ov" aria-hidden="true"></g>')

    # nodes and labels
    out.append('<g class="nodes">')
    labels_c = _spread([g["classes"][c["id"]][0] + g["classes"][c["id"]][1] / 2 for c in d["classes"]])
    for c, ly in zip(d["classes"], labels_c):
        y, h = g["classes"][c["id"]]
        total = sum(d["left"][c["id"]].values())
        tip = f"{c['name']}: {plural(total, 'part')} rest on it, counted once for this kind of root"
        out.append(f'<g class="nd" data-kind="class" data-id="{_e(c["id"])}" role="img" aria-label="{_e(tip)}"><title>{_e(tip)}</title>'
                   f'<rect x="{CLASS_X}" y="{y:.1f}" width="{NODE_W}" height="{h:.1f}" fill="{colour[c["id"]]}"/>'
                   f'<text x="{CLASS_X - 8}" y="{ly + 4:.1f}" text-anchor="end" font-size="12" fill="currentColor" class="lb">{_e(c["name"])} '
                   f'<tspan class="mut">{total}</tspan></text></g>')
    for layer in d["layers"]:
        y, h = g["layers"][layer]
        core = g["core"][layer]
        ls, rs = sum(d["left"][c["id"]].get(layer, 0) for c in d["classes"]), sum(d["right"].get(layer, {}).values())
        tip = f"{layer}: {plural(d['parts'][layer], 'part')}."
        if ls != d["parts"][layer]:
            tip += f" The bands on the left add up to {ls}: a part that rests on two kinds of root is in two bands."
        if rs != d["parts"][layer]:
            tip += f" The bands on the right add up to {rs}: a part in several cones is in several bands."
        out.append(f'<g class="nd" data-kind="layer" data-id="{_e(layer)}" role="img" aria-label="{_e(tip)}"><title>{_e(tip)}</title>'
                   f'<rect class="room" x="{LAYER_X}" y="{y:.1f}" width="{NODE_W}" height="{h:.1f}" fill="currentColor" fill-opacity=".14"/>'
                   f'<rect class="core" x="{LAYER_X}" y="{y:.1f}" width="{NODE_W}" height="{core:.1f}" fill="currentColor" fill-opacity=".78"/>'
                   f'<text x="{LAYER_X + NODE_W / 2}" y="{y - 6:.1f}" text-anchor="middle" font-size="11.5" fill="currentColor" class="lb lb-layer">{_e(layer)} '
                   f'<tspan class="mut">{d["parts"][layer]}</tspan></text></g>')
    labels_p = _spread([g["pipes"][p["id"]][0] + g["pipes"][p["id"]][1] / 2 for p in d["pipelines"]])
    for p, ly in zip(d["pipelines"], labels_p):
        y, h = g["pipes"][p["id"]]
        status = STATUS_WORDS.get(p["status"], p["status"])
        tip = f"{p['title']}. {plural(p['n'], 'part')} in its cone" + (f"; the pipeline is {status}" if status else "") + "."
        out.append(f'<g class="nd" data-kind="pipe" data-id="{_e(p["id"])}" role="img" aria-label="{_e(tip)}"><title>{_e(tip)}</title>'
                   f'<rect x="{PIPE_X}" y="{y:.1f}" width="{NODE_W}" height="{h:.1f}" fill="currentColor" fill-opacity=".78"/>'
                   f'<text x="{PIPE_X + NODE_W + 8}" y="{ly + 4:.1f}" font-size="12" fill="currentColor" class="lb">{_e(p["short"])} '
                   f'<tspan class="mut">{p["n"]}{" · " + _e(status) if status else ""}</tspan></text></g>')
    out.append("</g>")

    n_parts = sum(d["parts"].values())
    desc = (f"A flow diagram of {n_parts} parts of virgil in {len(d['layers'])} layers. On the left, {len(d['classes'])} kinds of root, "
            "each joined to the layers whose parts have a counted check against it. On the right, each layer joined to the "
            f"{len(d['pipelines'])} pipelines whose cone holds parts of it. The same counts are in the table below.")
    svg = (f'<svg viewBox="0 0 {WIDTH} {g["height"]:.0f}" width="{WIDTH}" height="{g["height"]:.0f}" role="group" aria-labelledby="vt-flow-t vt-flow-d" '
           f'style="min-width:{int(WIDTH * 0.72)}px;max-width:{WIDTH}px;width:100%;height:auto">'
           f'<title id="vt-flow-t">From kinds of root to pipelines</title><desc id="vt-flow-d">{_e(desc)}</desc>' + "".join(out) + "</svg>")

    embed = {
        "k": scales(d), "min": MIN_BAND, "x": [xc1, xl0, xl1, xp0],
        "sub": {c: {layer: per for layer, per in per_layer.items()} for c, per_layer in d["sub"].items()},
        "cls": {c["id"]: c["name"] for c in d["classes"]}, "colour": colour,
        "pipe": {p["id"]: {"short": p["short"], "title": p["title"], "n": p["n"], "status": p["status"]} for p in d["pipelines"]},
        "parts": d["parts"], "left_total": {c: sum(v.values()) for c, v in d["left"].items()},
        "right_total": {layer: sum(v.values()) for layer, v in d["right"].items()},
    }
    data = json.dumps(embed, separators=(",", ":")).replace("</", "<\\/")

    caption = (
        "Each band counts parts, on one scale within each half: on the left, the parts of a layer with a counted check against one kind of root; "
        "on the right, the parts of a layer in one pipeline's cone. A part can rest on several kinds of root and lie in several cones, so it is in several bands "
        "and the two halves do not add up to the same total; a layer's dark bar is as tall as it has parts, and the pale bar under it is room for the bands.")
    omitted = []
    if d["dropped"]["layers"]:
        many = len(d["dropped"]["layers"]) > 1
        omitted.append(f"the {' and '.join(d['dropped']['layers'])} layer{'s' if many else ''}, which feed{'' if many else 's'} no pipeline")
    for c in d["dropped"]["classes"]:
        omitted.append(f"{roots.get('classes', {}).get(c, {}).get('name', c).lower()}, which no part in these layers is checked against")
    omitted.append("the weak self-consistency root, which never counts")
    note = "Left out: " + "; ".join(omitted) + "."

    return (
        '<div class="vt-flow" id="vt-flow">'
        '<div class="vt-flow-scroll" role="region" aria-label="From kinds of root to pipelines; scrolls sideways on a small screen" tabindex="0">'
        + svg + '<div class="vt-flow-tip" aria-hidden="true" hidden="hidden"></div></div>'
        '<p class="vt-flow-live" aria-live="polite" role="status">Hover or focus a kind of root, a layer or a pipeline to see where it leads.</p>'
        f'<p class="vt-muted">{_e(caption)} {_e(note)}</p>'
        + _table(d) + f'<script type="application/json" id="vt-flow-data">{data}</script></div>'
    )


def _table(d):
    """The same counts as two tables, for screen readers and print."""
    head = "".join(f"<th scope=\"col\">{_e(layer)}</th>" for layer in d["layers"])
    rows = "".join(
        f'<tr><th scope="row">{_e(c["name"])}</th>' + "".join(f"<td>{d['left'][c['id']].get(layer, '')}</td>" for layer in d["layers"]) + "</tr>"
        for c in d["classes"])
    phead = "".join(f'<th scope="col">{_e(p["short"])}</th>' for p in d["pipelines"])
    prow = "".join(
        f'<tr><th scope="row">{_e(layer)}</th>' + "".join(f"<td>{d['right'].get(layer, {}).get(p['id'], '')}</td>" for p in d["pipelines"]) + "</tr>"
        for layer in d["layers"])
    return (
        '<details class="vt-fold vt-flow-table"><summary>The same counts as tables</summary>'
        '<p class="vt-muted">Parts with a counted check against each kind of root, by layer; a part on two kinds of root is in two rows.</p>'
        f'<div class="vt-matrix-wrap"><table class="vt-matrix"><thead><tr><td></td>{head}</tr></thead><tbody>{rows}</tbody></table></div>'
        '<p class="vt-muted">Parts of each layer in each pipeline\'s cone; a part in several cones is in several columns.</p>'
        f'<div class="vt-matrix-wrap"><table class="vt-matrix"><thead><tr><td></td>{phead}</tr></thead><tbody>{prow}</tbody></table></div>'
        "</details>"
    )
