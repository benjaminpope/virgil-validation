"""Reference implementation of the five functions in SPEC.md.

Readings chosen where the specification leaves room:

* ``visibility`` divides by the total flux, so V = 1 at zero baseline. A
  component with no ``diameter`` key (or ``diameter=None``) is a point source.
  ``u``, ``v`` and ``wavelength`` broadcast against each other.
* ``arg(V)`` is the principal value in (-pi, pi], with no unwrapping.
* ``inflate`` accepts ``combine="quadrature"`` (alias ``"rss"``) or
  ``combine="max"`` (alias ``"largest"``). ``scale=None`` means no scaling.
  Inputs are taken to be non-negative apart from ``reference``.
"""

import numpy as np
from scipy.special import j1

MAS_TO_RAD = np.pi / (180.0 * 3600.0 * 1000.0)


def visibility(components, u, v, wavelength):
    """Complex visibility of point sources and uniform disks.

    Parameters
    ----------
    components : sequence of dict
        Keys ``flux``, ``east`` and ``north`` (mas) and, for a disk,
        ``diameter`` (mas).
    u, v : array_like
        Baseline components towards east and north, in metres.
    wavelength : array_like
        Wavelength in metres.
    """
    u, v, wavelength = np.broadcast_arrays(
        np.asarray(u, dtype=float),
        np.asarray(v, dtype=float),
        np.asarray(wavelength, dtype=float),
    )
    frequency_east = u / wavelength
    frequency_north = v / wavelength
    radial_frequency = np.hypot(frequency_east, frequency_north)

    total = np.zeros(u.shape, dtype=complex)
    total_flux = 0.0
    for component in components:
        east = component["east"] * MAS_TO_RAD
        north = component["north"] * MAS_TO_RAD
        phase = -2.0 * np.pi * (frequency_east * east + frequency_north * north)
        envelope = np.ones(u.shape)
        diameter = component.get("diameter")
        if diameter is not None:
            x = np.pi * diameter * MAS_TO_RAD * radial_frequency
            # The limit of 2 J1(x) / x at x = 0 is 1, already in ``envelope``.
            np.divide(2.0 * j1(x), x, out=envelope, where=x != 0)
        total = total + component["flux"] * envelope * np.exp(1j * phase)
        total_flux = total_flux + component["flux"]
    return (total / total_flux)[()]


def projected_prediction(A, P, V):
    """Return ``A @ ln|V| + P @ arg(V)``."""
    V = np.asarray(V, dtype=complex)
    phase = np.angle(V)
    # A negative real number with imaginary part -0.0 gives -pi; use +pi.
    phase = np.where(phase == -np.pi, np.pi, phase)
    return np.asarray(A) @ np.log(np.abs(V)) + np.asarray(P) @ phase


def mixed_record_loglike(record, components):
    """Log likelihood of one record of projected coefficients.

    The record's (u, v) have the opposite sign to the ``visibility``
    convention, so the source is evaluated at (-u, -v).
    """
    V = visibility(
        components,
        -np.asarray(record["u"], dtype=float),
        -np.asarray(record["v"], dtype=float),
        record["wavelength_m"],
    )
    mean = projected_prediction(
        record["disco_logamp_model_operator"],
        record["disco_phase_model_operator"],
        V,
    )
    return gaussian_loglike(record["disco_coefficients"], mean, record["disco_sigma"])


def inflate(sigma, reference, scale, absolute, relative, combine):
    """Scale ``sigma``, then combine it with absolute and relative error terms.

    The terms are ``scale * sigma``, ``absolute`` and
    ``relative * |reference|``. A term given as None is left out. They are
    combined elementwise in quadrature or by taking the largest.
    """
    if combine in ("quadrature", "rss"):
        merge = np.hypot
    elif combine in ("max", "largest"):
        merge = np.maximum
    else:
        raise ValueError(f"combine must be 'quadrature' or 'max', not {combine!r}")

    result = np.array(sigma, dtype=float)
    if scale is not None:
        result = result * scale
    if absolute is not None:
        result = merge(result, absolute)
    if relative is not None:
        if reference is None:
            raise ValueError("a relative term needs a reference")
        result = merge(result, relative * np.abs(reference))
    return result[()]


def gaussian_loglike(y, m, s):
    """Sum of independent Gaussian log densities, normalization included."""
    y, m, s = np.broadcast_arrays(
        np.asarray(y, dtype=float),
        np.asarray(m, dtype=float),
        np.asarray(s, dtype=float),
    )
    z = (y - m) / s
    return float(np.sum(-0.5 * z**2 - np.log(s) - 0.5 * np.log(2.0 * np.pi)))


def _self_check():
    """Compare with closed-form values; raise AssertionError on any mismatch."""
    import math

    def check(name, got, expected):
        got = np.asarray(got)
        expected = np.asarray(expected)
        if got.shape != expected.shape or not np.allclose(
            got, expected, rtol=1e-11, atol=1e-12
        ):
            raise AssertionError(f"{name}: got {got!r}, expected {expected!r}")

    def point(flux, east=0.0, north=0.0):
        return {"flux": flux, "east": east, "north": north}

    mas = 4.84813681109536e-9  # one milliarcsecond in radians
    wavelength = 2.0e-6
    # Baseline giving a quarter cycle of phase for a 1 mas offset.
    quarter = wavelength / (4.0 * mas)

    # (1) Point sources and binaries.
    check(
        "point east",
        visibility([point(1.0, east=1.0)], quarter, 0.0, wavelength),
        -1j,
    )
    check(
        "point north",
        visibility([point(1.0, north=1.0)], 0.0, quarter, wavelength),
        -1j,
    )
    check(
        "point, baseline perpendicular to offset",
        visibility([point(1.0, east=1.0)], 0.0, quarter, wavelength),
        1.0 + 0j,
    )
    binary = [point(3.0), point(1.0, east=1.0)]
    check(
        "unequal binary",
        visibility(binary, [0.0, quarter, 2 * quarter, -quarter], 0.0, wavelength),
        [1.0, 0.75 - 0.25j, 0.5, 0.75 + 0.25j],
    )
    symmetric = [point(2.0, east=-1.0), point(2.0, east=1.0)]
    check(
        "symmetric binary is a cosine",
        visibility(symmetric, quarter / 1.5, 0.0, wavelength),
        math.cos(math.pi / 3.0) + 0j,
    )
    check(
        "wavelength broadcasting",
        visibility(binary, quarter, 0.0, [wavelength, wavelength / 2]),
        [0.75 - 0.25j, 0.5],
    )

    # (1) Uniform disks, against the power series of 2 J1(x) / x.
    def airy_series(x):
        return sum(
            (-1) ** k * (x / 2) ** (2 * k) / (math.factorial(k) * math.factorial(k + 1))
            for k in range(30)
        )

    diameter = 2.0
    x = np.array([0.0, 0.5, 2.0, 5.0])
    baseline = x * wavelength / (math.pi * diameter * mas)
    disk = [{"flux": 5.0, "east": 0.0, "north": 0.0, "diameter": diameter}]
    check(
        "disk on a 3-4-5 baseline",
        visibility(disk, 0.6 * baseline, 0.8 * baseline, wavelength),
        [airy_series(value) + 0j for value in x],
    )
    first_null = 3.8317059702075123 * wavelength / (math.pi * diameter * mas)
    check("disk first null", visibility(disk, first_null, 0.0, wavelength), 0j)
    offset_disk = [{"flux": 1.0, "east": 1.0, "north": 0.0, "diameter": diameter}]
    check(
        "offset disk is envelope times phase",
        visibility(offset_disk, quarter, 0.0, wavelength),
        -1j * airy_series(math.pi * diameter * mas * quarter / wavelength),
    )
    check(
        "zero baseline is normalized",
        visibility(disk + binary, 0.0, 0.0, wavelength),
        1.0 + 0j,
    )

    # (2) Hand-multiplied matrices with ln|V| = (-1, -2), arg V = (0.5, -0.25).
    V = [np.exp(-1.0 + 0.5j), np.exp(-2.0 - 0.25j)]
    check(
        "projection",
        projected_prediction([[1, 2], [0, 3]], [[4, 0], [1, 1]], V),
        [-3.0, -5.75],
    )
    check(
        "negative real visibility has phase +pi",
        projected_prediction([[0.0]], [[1.0]], [complex(-0.5, -0.0)]),
        [math.pi],
    )

    # (3) Record at +u means source at -u, so V = (3 + i) / 4 for this binary.
    s = np.array([0.1, 0.2])
    mean = np.array([2 * math.log(math.sqrt(10) / 4), 3 * math.atan(1 / 3)])
    record = {
        "u": np.array([quarter]),
        "v": np.array([0.0]),
        "wavelength_m": wavelength,
        "disco_coefficients": mean + s * np.array([1.0, -2.0]),
        "disco_sigma": s,
        "disco_logamp_model_operator": np.array([[2.0], [0.0]]),
        "disco_phase_model_operator": np.array([[0.0], [3.0]]),
    }
    check(
        "record likelihood",
        mixed_record_loglike(record, binary),
        -0.5 * (1 + 4) - math.log(0.1 * 0.2) - math.log(2 * math.pi),
    )

    # (4) Scaled sigma (3, 6), absolute 4, relative term (12, 8).
    sigma = [1.0, 2.0]
    ref = [-24.0, 16.0]
    cases = [
        (4.0, 0.5, "quadrature", [13.0, math.sqrt(116)]),
        (4.0, 0.5, "max", [12.0, 8.0]),
        (None, 0.5, "quadrature", [math.sqrt(153), 10.0]),
        (None, 0.5, "max", [12.0, 8.0]),
        (4.0, None, "quadrature", [5.0, math.sqrt(52)]),
        (4.0, None, "max", [4.0, 6.0]),
        (None, None, "quadrature", [3.0, 6.0]),
        (None, None, "max", [3.0, 6.0]),
    ]
    for absolute, relative, combine, expected in cases:
        check(
            f"inflate {absolute} {relative} {combine}",
            inflate(sigma, ref, 3.0, absolute, relative, combine),
            expected,
        )
    check(
        "inflate without a reference",
        inflate(sigma, None, 3.0, 4.0, None, "max"),
        [4.0, 6.0],
    )
    try:
        inflate(sigma, ref, 1.0, None, None, "median")
    except ValueError:
        pass
    else:
        raise AssertionError("inflate accepted an unknown combine rule")

    # (5) Gaussian log densities.
    log_2pi = math.log(2 * math.pi)
    check("standard normal at 0", gaussian_loglike(0.0, 0.0, 1.0), -0.5 * log_2pi)
    check(
        "two points",
        gaussian_loglike([1.0, 3.0], [0.0, 1.0], [1.0, 2.0]),
        -1.0 - math.log(2) - log_2pi,
    )
    check(
        "scalar sigma counts once per datum",
        gaussian_loglike([0.0, 0.0, 0.0], 0.0, 2.0),
        -3 * math.log(2) - 1.5 * log_2pi,
    )


if __name__ == "__main__":
    _self_check()
    print("All self-checks passed.")
