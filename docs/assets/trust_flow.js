/* From roots to pipelines: lights a selection in the figure scripts/trust_flow.py draws.
   The counts, the bands' ends and the exact-tracing table (sub) come from the page; this file only draws them.
   Without it the SVG is still the whole figure. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  function all(sel, root, fn) { Array.prototype.forEach.call((root || document).querySelectorAll(sel), fn); }
  function plural(n, w) { return n + " " + w + (n === 1 ? "" : "s"); }
  function reduced() { return window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches; }
  function fmt(v) { return (Math.round(v * 10) / 10).toString(); }
  // the same band as scripts/trust_flow.ribbon: level ends, thickness t
  function ribbon(x0, y0, x1, y1, t) {
    var xm = (x0 + x1) / 2;
    return "M" + fmt(x0) + "," + fmt(y0) + "C" + fmt(xm) + "," + fmt(y0) + " " + fmt(xm) + "," + fmt(y1) + " " + fmt(x1) + "," + fmt(y1) +
      "L" + fmt(x1) + "," + fmt(y1 + t) + "C" + fmt(xm) + "," + fmt(y1 + t) + " " + fmt(xm) + "," + fmt(y0 + t) + " " + fmt(x0) + "," + fmt(y0 + t) + "Z";
  }

  function init() {
    var root = document.getElementById("vt-flow");
    var dataEl = document.getElementById("vt-flow-data");
    if (!root || !dataEl || root.getAttribute("data-ready")) return;
    var D;
    try { D = JSON.parse(dataEl.textContent); } catch (err) { return; }
    var svg = root.querySelector("svg"), scroller = root.querySelector(".vt-flow-scroll"), tip = root.querySelector(".vt-flow-tip"),
        live = root.querySelector(".vt-flow-live"), ov = svg.querySelector(".ov");
    if (!svg || !scroller) return;
    root.setAttribute("data-ready", "1");
    var X = D.x;   // right edge of the class nodes, left and right edges of the layer nodes, left edge of the pipeline nodes

    // the lens (docs/assets/trust.js) selects a pipeline by its id in the hash; without it a pipeline is only lit
    var lens = null;
    try { lens = JSON.parse(document.getElementById("vt-data").textContent).cone; } catch (err) { lens = null; }
    function inLens(id) { return !!(lens && lens.cones && lens.cones[id] && document.getElementById("vt-cone")); }

    function lc(name) { return name.charAt(0).toLowerCase() + name.slice(1); }
    function pname(p) { return D.pipe[p].short; }
    var bandsL = [], bandsR = [], nodes = [];
    all(".bd.bl", svg, function (b) { bandsL.push(b); });
    all(".bd.br", svg, function (b) { bandsR.push(b); });
    all(".nd", svg, function (n) { nodes.push(n); });
    // the native tooltip would repeat ours: keep the words as aria-labels and data
    all("title", svg, function (t) { var p = t.parentNode; if (p !== svg) { p.setAttribute("data-tip", t.textContent); p.removeChild(t); } });
    bandsL.concat(bandsR).forEach(function (b) { b.setAttribute("aria-hidden", "true"); });

    function nodeEl(kind, id) {
      for (var i = 0; i < nodes.length; i++) if (nodes[i].getAttribute("data-kind") === kind && nodes[i].getAttribute("data-id") === id) return nodes[i];
      return null;
    }
    function sub(c, l, p) { var a = D.sub[c]; return (a && a[l] && a[l][p]) || 0; }
    function overlay(band, n, colour, left) {
      var y = band.getAttribute("data-y").split(" ").map(Number), t = Math.min(y[2], Math.max(n * D.k[left ? 0 : 1], D.min));
      var p = document.createElementNS(NS, "path");
      p.setAttribute("d", left ? ribbon(X[0], y[0], X[1], y[1], t) : ribbon(X[2], y[0], X[3], y[1], t));
      p.setAttribute("fill", colour);
      p.setAttribute("fill-opacity", "1");
      ov.appendChild(p);
    }
    function on(el) { el.classList.add("vt-on"); }

    // each returns the sentence for the live line
    function lightClass(c) {
      var colour = D.colour[c], per = {}, total = D.left_total[c];
      on(nodeEl("class", c));
      bandsL.forEach(function (b) { if (b.getAttribute("data-c") === c) { on(b); on(nodeEl("layer", b.getAttribute("data-l"))); } });
      bandsR.forEach(function (b) {
        var l = b.getAttribute("data-l"), p = b.getAttribute("data-p"), s = sub(c, l, p);
        if (!s) return;
        overlay(b, s, colour, false);
        per[p] = (per[p] || 0) + s; on(nodeEl("pipe", p));
      });
      var parts = Object.keys(per).filter(function (p) { return per[p]; }).map(function (p) { return pname(p) + " " + per[p]; });
      return D.cls[c] + ": " + plural(total, "part") + " rest on it. Of those, the parts in the cone of each pipeline: " + (parts.join(", ") || "none") + ".";
    }
    function lightPipe(p) {
      var per = {}, ptitle = D.pipe[p];
      on(nodeEl("pipe", p));
      bandsR.forEach(function (b) { if (b.getAttribute("data-p") === p) { on(b); on(nodeEl("layer", b.getAttribute("data-l"))); } });
      bandsL.forEach(function (b) {
        var c = b.getAttribute("data-c"), l = b.getAttribute("data-l"), s = sub(c, l, p);
        if (!s) return;
        overlay(b, s, D.colour[c], true);
        per[c] = (per[c] || 0) + s; on(nodeEl("class", c));
      });
      var parts = Object.keys(per).map(function (c) { return per[c] + " on " + lc(D.cls[c]); });
      return ptitle.short + ": " + plural(ptitle.n, "part") + " in its cone. Of those, resting on each kind of root: " + (parts.join(", ") || "none") + "." +
        (inLens(p) ? " Select it to show its cone in the skyline above." : "");
    }
    function lightLayer(l) {
      on(nodeEl("layer", l));
      var ins = [], outs = [];
      bandsL.forEach(function (b) { if (b.getAttribute("data-l") === l) { on(b); on(nodeEl("class", b.getAttribute("data-c"))); ins.push(b); } });
      bandsR.forEach(function (b) { if (b.getAttribute("data-l") === l) { on(b); on(nodeEl("pipe", b.getAttribute("data-p"))); outs.push(b); } });
      var left = ins.map(function (b) { return b.getAttribute("data-n") + " on " + lc(D.cls[b.getAttribute("data-c")]); });
      var right = outs.map(function (b) { return b.getAttribute("data-n") + " in " + pname(b.getAttribute("data-p")); });
      return l + ": " + plural(D.parts[l], "part") + ". Resting on a kind of root: " + (left.join(", ") || "none") +
        ". In a pipeline's cone: " + (right.join(", ") || "none") + ". A part counts in every band it belongs to.";
    }
    function lightBand(b) {
      on(b);
      var l = b.getAttribute("data-l"), n = +b.getAttribute("data-n"), c = b.getAttribute("data-c"), p = b.getAttribute("data-p");
      on(nodeEl("layer", l));
      if (c) { on(nodeEl("class", c)); return n + " " + (n === 1 ? "part" : "parts") + " of " + l + " rest on " + lc(D.cls[c]) + "."; }
      on(nodeEl("pipe", p));
      return n + " " + (n === 1 ? "part" : "parts") + " of " + l + (n === 1 ? " is" : " are") + " in the cone of " + pname(p) + ".";
    }

    var pinned = null, hover = null, current = null;
    function show(sel) {
      all(".vt-on", svg, function (el) { el.classList.remove("vt-on"); });
      ov.textContent = "";
      var text = "";
      if (sel) {
        root.classList.add("vt-lit");
        if (sel.kind === "class") text = lightClass(sel.id);
        else if (sel.kind === "pipe") text = lightPipe(sel.id);
        else if (sel.kind === "layer") text = lightLayer(sel.id);
        else if (sel.kind === "band") text = lightBand(sel.el);
      } else {
        root.classList.remove("vt-lit");
      }
      live.textContent = text || "Hover or focus a kind of root, a layer or a pipeline to see where it leads. Select one to keep it lit.";
      return text;
    }
    function refresh() {
      var sel = hover || pinned;
      var key = sel ? sel.kind + "|" + (sel.id || "") : "";
      if (key !== current) { current = key; show(sel); }
    }
    function setTip(text, ev) {
      if (!text || !ev) { tip.hidden = true; return; }
      var first = text.split(/\.\s/)[0];   // the pointer sees the first sentence; the line under the figure has the rest
      tip.textContent = first === text ? text : first + "."; tip.hidden = false;
      var r = scroller.getBoundingClientRect(), x = ev.clientX - r.left + scroller.scrollLeft + 14, y = ev.clientY - r.top + 14;
      tip.style.left = Math.max(0, Math.min(x, scroller.scrollWidth - tip.offsetWidth - 4)) + "px";
      tip.style.top = Math.min(y, scroller.clientHeight - tip.offsetHeight - 2) + "px";
    }

    function goLens(id) {
      var target = document.querySelector(".vt-sky");
      try { location.hash = "#" + encodeURIComponent(id); } catch (err) { /* ignore */ }
      if (target) target.scrollIntoView({block: "start", behavior: reduced() ? "auto" : "smooth"});
    }
    function pick(n) { return {kind: n.getAttribute("data-kind"), id: n.getAttribute("data-id")}; }
    function same(a, b) { return a && b && a.kind === b.kind && a.id === b.id; }
    function activate(n) {
      var s = pick(n);
      pinned = same(pinned, s) && s.kind !== "pipe" ? null : s;
      refresh();
      if (s.kind === "pipe" && inLens(s.id)) goLens(s.id);
    }

    nodes.forEach(function (n) {
      var kind = n.getAttribute("data-kind");
      n.setAttribute("tabindex", "0"); n.setAttribute("role", "button");
      if (kind === "pipe" && inLens(n.getAttribute("data-id"))) n.setAttribute("aria-label", n.getAttribute("aria-label") + " Select to show its cone in the skyline.");
      n.addEventListener("mouseenter", function (ev) { hover = pick(n); refresh(); setTip(live.textContent, ev); });
      n.addEventListener("mousemove", function (ev) { setTip(live.textContent, ev); });
      n.addEventListener("mouseleave", function () { hover = null; refresh(); setTip(null); });
      n.addEventListener("focus", function () {
        n.classList.add("vt-focus"); hover = pick(n); refresh();
        var r = n.getBoundingClientRect(); setTip(live.textContent, {clientX: r.right, clientY: r.top});
      });
      n.addEventListener("blur", function () { n.classList.remove("vt-focus"); hover = null; refresh(); setTip(null); });
      n.addEventListener("click", function (ev) { ev.stopPropagation(); activate(n); });
      n.addEventListener("keydown", function (ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); activate(n); } });
    });
    bandsL.concat(bandsR).forEach(function (b) {
      b.addEventListener("mouseenter", function (ev) { hover = {kind: "band", id: b.getAttribute("data-c") + "|" + b.getAttribute("data-l") + "|" + (b.getAttribute("data-p") || ""), el: b}; refresh(); setTip(live.textContent, ev); });
      b.addEventListener("mousemove", function (ev) { setTip(live.textContent, ev); });
      b.addEventListener("mouseleave", function () { hover = null; refresh(); setTip(null); });
    });
    svg.addEventListener("click", function () { if (pinned) { pinned = null; refresh(); } });
    document.addEventListener("keydown", function (ev) { if (ev.key === "Escape" && pinned) { pinned = null; refresh(); } });
  }
  if (typeof document$ !== "undefined") document$.subscribe(init); else document.addEventListener("DOMContentLoaded", init);
})();
