"""Period limits, anchor epochs, alias cells and a single-night binary check.

Times are in days, positions in mas (x East, y North), baselines and
wavelengths in metres. Inputs to be refused raise ``ValueError``.
"""

import numpy as np

MAS = np.pi / (180.0 * 3600.0 * 1000.0)  # radians per milliarcsecond


def _refuse(condition, message):
    if condition:
        raise ValueError(message)


def _spd(covariance):
    """Return a 2x2 symmetric positive-definite matrix, or refuse."""
    c = np.asarray(covariance, dtype=float)
    _refuse(c.shape != (2, 2) or not np.all(np.isfinite(c)), "covariance must be finite 2x2")
    _refuse(not np.isclose(c[0, 1], c[1, 0], rtol=1e-8, atol=0.0), "covariance not symmetric")
    _refuse(not (c[0, 0] > 0 and c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0] > 0),
            "covariance not positive definite")
    return c


def _observations(times, covariances):
    """Times, the indices with a position, and each position error (nan if none)."""
    t = np.asarray(times, dtype=float)
    _refuse(t.ndim != 1 or t.size == 0 or not np.all(np.isfinite(t)), "bad times")
    _refuse(len(covariances) != t.size, "need one covariance (or None) per time")
    error = np.full(t.size, np.nan)
    for i, c in enumerate(covariances):
        if c is not None:
            c = _spd(c)
            error[i] = np.sqrt((c[0, 0] + c[1, 1]) / 2.0)
    return t, [i for i in range(t.size) if covariances[i] is not None], error


def period_limits(times, covariances, a_range=(1.0, 30.0), p_range=None,
                  gap_days=0.5, p_floor=0.2):
    """Limits of the log-uniform period prior.

    Without ``p_range``: the lower limit is max(2 dt, p_floor), dt the smallest
    spacing of the mean times of groups (chains with gaps <= gap_days); the
    upper limit is 2 pi a_range[1] span / sigma_min. ``n0_mass`` is the prior
    mass of periods longer than the time span.
    """
    t, have, error = _observations(times, covariances)
    span = float(t.max() - t.min())
    sigma_min = float(min(error[i] for i in have)) if have else float("nan")
    a_hi = float(a_range[1])
    if p_range is not None:
        lo, hi = (float(p) for p in p_range)
        binding = "p_range"
    else:
        _refuse(len(have) < 2, "need at least two observations with a position")
        s = np.sort(t)
        groups = np.split(s, np.nonzero(np.diff(s) > gap_days)[0] + 1)
        _refuse(len(groups) < 2, "need at least two separate groups of times")
        dt = float(np.min(np.diff([g.mean() for g in groups])))
        lo = float(max(2.0 * dt, p_floor))
        binding = "2dt_min" if 2.0 * dt >= p_floor else "p_floor"
        hi = float(2.0 * np.pi * a_hi * span / sigma_min)
    _refuse(not (0 < lo < hi < np.inf), "need 0 < p_cut < p_max")
    # log-uniform mass of (span, hi], clipped to the prior range
    start = min(max(span, lo), hi)
    n0_mass = float(np.log(hi / start) / np.log(hi / lo))
    return {"p_cut": lo, "p_max": hi, "overridden": p_range is not None,
            "binding": binding, "a_hi": a_hi, "span": span,
            "sigma_min": sigma_min, "n0_mass": n0_mass}


def anchor_indices(times, covariances):
    """Indices of the best position in the first and in the last quarter of the span.

    An empty quarter is replaced by the earliest (latest) position; if both
    choices coincide, the earliest and latest positions are returned. Ties go
    to the first in input order.
    """
    t, have, error = _observations(times, covariances)
    _refuse(len(have) < 2, "need at least two observations with a position")
    _refuse(len({t[i] for i in have}) < 2, "all positions share one time")
    t0, t1 = t.min(), t.max()
    q = (t1 - t0) / 4.0
    earliest = min(have, key=lambda i: t[i])
    latest = max(have, key=lambda i: t[i])
    head = [i for i in have if t[i] <= t0 + q]
    tail = [i for i in have if t[i] >= t1 - q]
    first = min(head, key=lambda i: error[i]) if head else earliest
    last = min(tail, key=lambda i: error[i]) if tail else latest
    if first == last:
        return (earliest, latest)
    return (first, last)


def cells(t_a, t_b, p_cut, p_max, p_edges=None):
    """Alias cells |T/P - N| < 1/2, T = |t_b - t_a|, cut to [p_cut, p_max].

    Returned by increasing N (decreasing period) with the natural log of each
    cell's log-uniform prior mass. ``p_edges`` replaces the interior
    boundaries, listed in decreasing period.
    """
    T = abs(float(t_b) - float(t_a))
    p_cut, p_max = float(p_cut), float(p_max)
    _refuse(not np.isfinite(T), "bad times")
    _refuse(not (0 < p_cut < p_max < np.inf), "need 0 < p_cut < p_max")
    found = []
    for n in range(max(0, int(np.floor(T / p_max - 0.5))), int(np.ceil(T / p_cut + 0.5)) + 1):
        lo = max(T / (n + 0.5), p_cut)
        hi = min(T / (n - 0.5), p_max) if n > 0 else p_max
        if hi > lo:
            found.append([n, lo, hi])
    if p_edges is not None:
        edges = np.asarray(p_edges, dtype=float)
        _refuse(edges.ndim != 1 or edges.size != len(found) - 1, "wrong number of edges")
        _refuse(not np.all((edges > p_cut) & (edges < p_max)), "edge outside (p_cut, p_max)")
        _refuse(not np.all(np.diff(edges) < 0), "edges must strictly decrease")
        bounds = [p_max, *(float(e) for e in edges), p_cut]
        found = [[c[0], bounds[i + 1], bounds[i]] for i, c in enumerate(found)]
    total = np.log(p_max / p_cut)
    return [{"n": n, "p_lo": lo, "p_hi": hi,
             "log_mass": float(np.log(np.log(hi / lo) / total))} for n, lo, hi in found]


def visibility(x, y, f, u, v, wavelength):
    """Complex visibility of a unit primary at the origin and a companion (x, y, f)."""
    u, v, wavelength = (np.asarray(a, dtype=float) for a in (u, v, wavelength))
    phase = -2.0 * np.pi * (u * (x * MAS) + v * (y * MAS)) / wavelength
    return (1.0 + f * np.exp(1j * phase)) / (1.0 + f)


def squared_and_closure(x, y, f, data):
    """Model squared visibilities and closure phases arg ab + arg bc - arg ac (rad).

    The closure phases are the plain sum of arguments (not re-wrapped), and
    empty if the data set has none.
    """
    V = np.atleast_1d(visibility(x, y, f, data["u"], data["v"], data["wavel"]))
    if data.get("phi") is None or len(data["phi"]) == 0:
        return np.abs(V) ** 2, np.empty(0)
    arg = np.angle(V)
    i1, i2, i3 = (np.asarray(data[k], dtype=int) for k in ("i_cps1", "i_cps2", "i_cps3"))
    return np.abs(V) ** 2, arg[i1] + arg[i2] - arg[i3]


def marginal_loglike(x, y, f, data, dof=1.0):
    """-dof * sum over non-empty blocks of (nu/2) ln(chi2).

    Blocks: squared visibilities, and closure phases with the periodic residual
    2 sin(difference / 2).
    """
    vis2, closure = squared_and_closure(x, y, f, data)
    blocks = [(vis2 - np.asarray(data["vis"], dtype=float)) / np.asarray(data["d_vis"], dtype=float)]
    if closure.size:
        delta = closure - np.asarray(data["phi"], dtype=float)
        blocks.append(2.0 * np.sin(delta / 2.0) / np.asarray(data["d_phi"], dtype=float))
    return float(-dof * sum(r.size / 2.0 * np.log(np.sum(r ** 2)) for r in blocks if r.size))


def distance(offset, covariance):
    """Mahalanobis length sqrt(d^T C^-1 d) of a 2-vector offset."""
    d = np.asarray(offset, dtype=float)
    _refuse(d.shape != (2,) or not np.all(np.isfinite(d)), "offset must be a finite 2-vector")
    return float(np.sqrt(d @ np.linalg.solve(_spd(covariance), d)))


def night_rule(data, peak, covariance, predicted, k_sigma=3.0, delta_nats=10.0, dof=1.0):
    """Flag a night whose peak is far from the prediction yet barely preferred.

    A predicted flux ratio above 1 is relabelled to (-x, -y, 1/f). Flagged when
    distance > k_sigma and gap <= delta_nats, where gap is the marginal log
    likelihood at the peak (flux min(f, 1)) minus that at the prediction.
    """
    x, y, f = (float(a) for a in peak)
    xp, yp, fp = (float(a) for a in predicted)
    if fp > 1.0:
        xp, yp, fp = -xp, -yp, 1.0 / fp
    d = distance((xp - x, yp - y), covariance)
    gap = (marginal_loglike(x, y, min(f, 1.0), data, dof)
           - marginal_loglike(xp, yp, fp, data, dof))
    return {"flagged": bool(d > k_sigma and gap <= delta_nats), "distance": d, "gap": float(gap)}


def _refused(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError:
        return True
    return False


def _self_check():
    """Closed-form and hand-computed cases for every function."""
    close = np.isclose

    def iso(sigma):
        return [[sigma ** 2, 0.0], [0.0, sigma ** 2]]

    # period_limits: groups at 0.05, 10, 100 -> dt = 9.95; unsorted input
    covs = [iso(2.0), [[1.0, 0.0], [0.0, 7.0]], iso(0.5), None]
    r = period_limits([10, 0, 0.1, 100], covs)
    assert close(r["p_cut"], 19.9) and close(r["p_max"], 12000 * np.pi)
    assert r["binding"] == "2dt_min" and r["overridden"] is False
    assert r["span"] == 100 and r["sigma_min"] == 0.5 and r["a_hi"] == 30
    assert close(r["n0_mass"], np.log(120 * np.pi) / np.log(12000 * np.pi / 19.9))
    two = [iso(1.0)] * 2
    r = period_limits([0, 0.01], two, gap_days=0.001)
    assert r["binding"] == "p_floor" and r["p_cut"] == 0.2 and r["n0_mass"] == 1.0
    assert period_limits([0, 0.125], two, gap_days=0.01, p_floor=0.25)["binding"] == "2dt_min"
    r = period_limits([0, 0.4, 0.8, 10], [iso(1.0)] * 4)  # one chain, mean 0.4
    assert close(r["p_cut"], 19.2)
    r = period_limits([10, 0], [None, None], p_range=(2, 50))
    assert (r["p_cut"], r["p_max"], r["binding"], r["overridden"]) == (2, 50, "p_range", True)
    assert np.isnan(r["sigma_min"]) and close(r["n0_mass"], 0.5)
    assert period_limits([5, 5], two, p_range=(2, 50))["n0_mass"] == 1.0
    assert period_limits([0, 100], two, p_range=(2, 50))["n0_mass"] == 0.0
    assert _refused(period_limits, [0, 10], [iso(1.0), None])
    assert _refused(period_limits, [0, 0.3], two)  # a single group
    assert _refused(period_limits, [0, 10], [iso(1e6)] * 2)  # hi < lo
    assert _refused(period_limits, [0, 10], two, p_range=(5, 5))
    assert _refused(period_limits, [0, 10], [[[1, 2], [2, 1]], iso(1.0)])
    assert _refused(period_limits, [0, 10], [[[1, 0.5], [0, 1]], iso(1.0)])

    # anchor_indices
    covs = [iso(s) for s in (2.0, 1.0, 0.1, 3.0, 4.0)]
    assert anchor_indices([0, 1, 5, 9, 10], covs) == (1, 3)
    assert anchor_indices([10, 9, 5, 1, 0], covs) == (3, 1)
    assert anchor_indices([0, 5, 10], [None, iso(3.0), iso(1.0)]) == (1, 2)  # empty head
    assert anchor_indices([0, 5, 10], [iso(3.0), iso(1.0), None]) == (0, 1)  # empty tail
    assert anchor_indices([0, 9, 10], [None, iso(1.0), iso(2.0)]) == (1, 2)  # coincide
    assert _refused(anchor_indices, [0, 10], [iso(1.0), None])
    assert _refused(anchor_indices, [3, 3, 10], [iso(1.0), iso(1.0), None])

    # cells: T = 10 on [4, 40] gives boundaries 20 and 20/3
    c = cells(10, 0, 4, 40)
    assert [k["n"] for k in c] == [0, 1, 2]
    assert close([k["p_lo"] for k in c], [20, 20 / 3, 4]).all()
    assert close([k["p_hi"] for k in c], [40, 20, 20 / 3]).all()
    assert close([np.exp(k["log_mass"]) for k in c], np.log([2, 3, 5 / 3]) / np.log(10)).all()
    c = cells(0, 10, 4, 40, p_edges=[18, 7])
    assert [(k["p_lo"], k["p_hi"]) for k in c] == [(18, 40), (7, 18), (4, 7)]
    assert close(sum(np.exp(k["log_mass"]) for k in c), 1.0)
    c = cells(0, 10, 1, 4)
    assert [k["n"] for k in c] == list(range(3, 11))
    assert close(sum(np.exp(k["log_mass"]) for k in c), 1.0)
    c = cells(2, 2, 1, 4, p_edges=[])
    assert len(c) == 1 and c[0]["n"] == 0 and c[0]["log_mass"] == 0.0
    for edges in ([18], [7, 18], [18, 18], [40, 7], [18, 4]):
        assert _refused(cells, 0, 10, 4, 40, p_edges=edges)
    assert _refused(cells, 0, 10, 4, 4) and _refused(cells, 0, 10, 0, 4)

    # visibility and models: u = lam / (4 X) is a quarter cycle for x = 1 mas
    lam = 2e-6
    quarter = lam / (4 * MAS)
    assert close(visibility(1, 0, 0.5, quarter, 0, lam), (1 - 0.5j) / 1.5)
    assert close(visibility(0, 1, 0.5, 0, 2 * quarter, lam), 1 / 3)
    assert close(visibility(1, 0, 0.5, 0, quarter, lam), 1.0)
    data = {"u": np.array([1, 1, 2]) * quarter, "v": np.zeros(3), "wavel": np.full(3, lam),
            "vis": np.zeros(3), "d_vis": np.full(3, 0.1)}
    vis2, cp = squared_and_closure(1, 0, 0.5, data)
    assert close(vis2, [5 / 9, 5 / 9, 1 / 9]).all() and cp.size == 0
    data["vis"] = vis2 + 0.1  # chi2 = 3 from three values
    assert close(marginal_loglike(1, 0, 0.5, data), -1.5 * np.log(3))
    data.update(phi=np.zeros(1), d_phi=np.array([0.1]), i_cps1=[0], i_cps2=[1], i_cps3=[2])
    cp = squared_and_closure(1, 0, 0.5, data)[1]
    assert close(cp, [-2 * np.arctan(0.5)]).all()
    data["phi"] = cp + 2 * np.arcsin(0.1) + 2 * np.pi  # chi2 = 4, periodic
    assert close(marginal_loglike(1, 0, 0.5, data), -1.5 * np.log(3) - 0.5 * np.log(4))
    assert close(marginal_loglike(1, 0, 0.5, data, dof=0.5),
                 0.5 * (-1.5 * np.log(3) - 0.5 * np.log(4)))

    # distance
    assert close(distance((3, 4), np.eye(2)), 5)
    assert close(distance((3, 4), [[9, 0], [0, 16]]), np.sqrt(2))
    assert close(distance((1, 1), [[2, 1], [1, 2]]), np.sqrt(2 / 3))
    assert _refused(distance, (1, 1), [[1, 1], [1, 1]])

    # night_rule: one V^2 = 0.5; peak model 0.25, prediction model 1/9
    one = {"u": np.array([2 * quarter]), "v": np.zeros(1), "wavel": np.array([lam]),
           "vis": np.array([0.5]), "d_vis": np.array([1.0])}
    peak, pred = (1, 0, 1 / 3), (5, 0, 0.5)
    for predicted in (pred, (-5, 0, 2.0)):
        r = night_rule(one, peak, np.eye(2), predicted)
        assert r["flagged"] is True and close(r["distance"], 4) and close(r["gap"], np.log(14 / 9))
    assert night_rule(one, peak, np.eye(2), pred, k_sigma=4.0 + 1e-9)["flagged"] is False
    assert night_rule(one, peak, np.eye(2), pred, delta_nats=0.4)["flagged"] is False
    assert close(night_rule(one, peak, np.eye(2), pred, dof=2.0)["gap"], 2 * np.log(14 / 9))
    r = night_rule(one, (1, 0, 2.0), np.eye(2), pred)  # peak flux clipped to 1
    assert close(r["gap"], np.log(7 / 9))
    r = night_rule(one, peak, np.eye(2), peak)
    assert r["flagged"] is False and r["distance"] == 0 and r["gap"] == 0
    assert _refused(night_rule, one, peak, np.zeros((2, 2)), pred)


if __name__ == "__main__":
    _self_check()
    print("reference.py: all self-checks passed")
