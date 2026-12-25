"""Reference model for a binary photocentre seen by a scanning telescope.

Written from SPEC.md with NumPy and SciPy only.  Run as a script to execute the
self-checks.

Global conventions
------------------
* Sky offsets are always returned in the order ``(east, north)``, in mas, on the
  tangent plane.  "East" is the direction of increasing right ascension (an
  offset in alpha*cos(delta)).
* The line-of-sight axis, where mentioned, is positive AWAY from the observer.
* Position angles are measured from North (0 deg) through East (90 deg).
* All input angles (i, omega, Omega, psi) are in DEGREES.  Only
  ``solve_kepler`` works in radians.
* Times are in days.  Any time system may be used (BJD, days from a reference
  epoch, ...) as long as ``t``, ``T`` and ``t0`` share it.
* 1 Julian year = 365.25 days.

Precision of the inputs
-----------------------
A double near BJD 2.46e6 is spaced 4.7e-10 day apart, so rounding of ``t``
itself can move a position by about ``1e-8 a / P_days`` at periastron of an
e = 0.95 orbit.  To keep 1e-10 relative accuracy for periods shorter than
roughly 100 days, pass ``t``, ``T`` (and ``t0``) as days from a nearby
reference epoch instead of full Julian dates.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import norm

__all__ = [
    "JULIAN_YEAR_DAYS",
    "solve_kepler",
    "relative_position",
    "photocentre_offset",
    "barycentre_position",
    "along_scan",
    "log_density",
]

JULIAN_YEAR_DAYS = 365.25

# Each bisection halves a bracket of width 2e < 2 rad, so 64 halvings leave it
# far below the spacing of doubles for any anomaly that matters.
_BISECTIONS = 64


def solve_kepler(mean_anomaly, e):
    """Solve Kepler's equation ``E - e sin E = M`` by vectorised bisection.

    Parameters
    ----------
    mean_anomaly : float or array
        Mean anomaly M, in RADIANS.  Any real value; it is first reduced to
        [-pi, pi].
    e : float
        Eccentricity, dimensionless, 0 <= e < 1.

    Returns
    -------
    ndarray
        Eccentric anomaly E in radians, in [-pi, pi], for the reduced M (same
        shape as ``mean_anomaly``).

    Notes
    -----
    Since ``E - M = e sin E`` lies in [-e, e], the root is always bracketed by
    [M - e, M + e].  The function ``E - e sin E - M`` increases monotonically,
    so the root is unique and bisection cannot fail.  Newton's method is not
    used.
    """
    if not 0.0 <= e < 1.0:
        raise ValueError("eccentricity must satisfy 0 <= e < 1")
    m = np.asarray(mean_anomaly, dtype=float)
    m = np.where(np.abs(m) > np.pi, np.remainder(m + np.pi, 2 * np.pi) - np.pi, m)
    lo = m - e
    hi = m + e
    for _ in range(_BISECTIONS):
        mid = 0.5 * (lo + hi)
        below = mid - e * np.sin(mid) - m < 0.0
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def relative_position(t, P, e, i, omega, Omega, a, T):
    """Sky position of the secondary relative to the primary.

    Parameters
    ----------
    t : float or array
        Times of observation, days.
    P : float
        Orbital period, days, > 0.
    e : float
        Eccentricity, 0 <= e < 1.
    i : float
        Inclination, degrees, 0 to 180.  0 to 90: position angle increases with
        time (North towards East).  90 to 180: it decreases.
    omega : float
        Argument of periastron of the SECONDARY's orbit relative to the primary,
        degrees, measured in the orbital plane from the node below towards the
        direction of motion.  (The primary's own barycentric orbit has
        omega + 180 deg.)
    Omega : float
        Position angle (North through East), degrees, of the node at which the
        secondary RECEDES from the observer (positive relative radial
        velocity).
    a : float
        Semimajor axis of the RELATIVE orbit, mas (angular size).
    T : float
        A time of periastron passage, days, same time system as ``t``.

    Returns
    -------
    east, north : ndarray
        Offsets (secondary minus primary) in mas, East and North, with the
        shape of ``t``.

    Notes
    -----
    Uses the Thiele-Innes constants with X = cos E - e and
    Y = sqrt(1 - e^2) sin E::

        north = A X + F Y
        east  = B X + G Y
    """
    if not P > 0.0:
        raise ValueError("period must be positive")

    # fmod is exact, so the only rounding before the phase is in t - T.
    dt = np.fmod(np.asarray(t, dtype=float) - T, P)
    dt = np.where(dt > 0.5 * P, dt - P, dt)
    dt = np.where(dt < -0.5 * P, dt + P, dt)
    ecc_anomaly = solve_kepler(2 * np.pi * (dt / P), e)

    x = np.cos(ecc_anomaly) - e
    y = np.sqrt((1.0 - e) * (1.0 + e)) * np.sin(ecc_anomaly)

    ci = np.cos(np.radians(i))
    cw, sw = np.cos(np.radians(omega)), np.sin(np.radians(omega))
    cO, sO = np.cos(np.radians(Omega)), np.sin(np.radians(Omega))

    ti_a = a * (cw * cO - sw * sO * ci)
    ti_b = a * (cw * sO + sw * cO * ci)
    ti_f = a * (-sw * cO - cw * sO * ci)
    ti_g = a * (-sw * sO + cw * cO * ci)

    east = ti_b * x + ti_g * y
    north = ti_a * x + ti_f * y
    return east, north


def photocentre_offset(east_rel, north_rel, mass_fraction, light_fraction):
    """Offset of the photocentre from the barycentre of an unresolved binary.

    Derivation: let r1, r2 be the component positions and r = r2 - r1.  The
    barycentre is R = (m1 r1 + m2 r2)/(m1 + m2) = r1 + B r, and the photocentre
    is C = (F1 r1 + F2 r2)/(F1 + F2) = r1 + b r.  Therefore

        C - R = (b - B) r .

    This assumes the photocentre is the flux-weighted mean position, i.e. the
    separation is small compared with the instrument's resolution.

    Parameters
    ----------
    east_rel, north_rel : float or array
        Secondary minus primary, mas (from ``relative_position``).
    mass_fraction : float
        B = m2 / (m1 + m2), 0 to 1, subscript 2 being the secondary.
    light_fraction : float
        b = F2 / (F1 + F2), 0 to 1, fluxes in the observing band.

    Returns
    -------
    east, north : ndarray
        Photocentre minus barycentre, mas.  The sign is that of (b - B): for a
        dark secondary (b = 0) the photocentre is the primary, on the opposite
        side of the barycentre from the secondary.
    """
    factor = light_fraction - mass_fraction
    return (
        factor * np.asarray(east_rel, dtype=float),
        factor * np.asarray(north_rel, dtype=float),
    )


def barycentre_position(t, t0, east0, north0, pm_east, pm_north):
    """Position of the barycentre in uniform linear motion.

    Parameters
    ----------
    t : float or array
        Times, days.
    t0 : float
        Reference epoch, days, same time system as ``t``.
    east0, north0 : float
        Barycentre offset from the coordinate origin at t0, mas.
    pm_east, pm_north : float
        Proper motion, mas per Julian year (365.25 days).  ``pm_east`` is
        mu_alpha* = mu_alpha cos(delta).

    Returns
    -------
    east, north : ndarray
        Barycentre offset at ``t``, mas, without parallax (see ``along_scan``).
    """
    years = (np.asarray(t, dtype=float) - t0) / JULIAN_YEAR_DAYS
    return east0 + pm_east * years, north0 + pm_north * years


def along_scan(east, north, psi, parallax, parallax_factor):
    """One-dimensional (along-scan) coordinate of a sky position.

        w = east sin(psi) + north cos(psi) + parallax * parallax_factor

    Parameters
    ----------
    east, north : float or array
        Position without parallax, mas.  For a binary this is the barycentre
        position plus the photocentre offset.
    psi : float or array
        Position angle of the scan direction (the direction of increasing w),
        DEGREES, from North through East: psi = 0 measures North, psi = 90
        measures East.
    parallax : float
        Parallax, mas.
    parallax_factor : float or array
        Along-scan parallax factor, dimensionless, already projected on the scan
        direction; its sign is such that it is ADDED as written above.

    Returns
    -------
    ndarray
        Along-scan coordinate, mas, with the broadcast shape of the inputs.
    """
    psi_rad = np.radians(np.asarray(psi, dtype=float))
    return (
        np.asarray(east, dtype=float) * np.sin(psi_rad)
        + np.asarray(north, dtype=float) * np.cos(psi_rad)
        + parallax * np.asarray(parallax_factor, dtype=float)
    )


def log_density(data, model, sigma, jitter):
    """Gaussian log density of independent measurements with extra scatter.

        ln p = -1/2 sum_k [ (d_k - m_k)^2 / v_k + ln(2 pi v_k) ],
        v_k  = sigma_k^2 + s^2

    Parameters
    ----------
    data, model : array
        Measured and predicted along-scan coordinates, mas.
    sigma : float or array
        Quoted 1-sigma errors sigma_k, mas, >= 0.
    jitter : float
        Extra independent scatter s, mas, >= 0, added in quadrature.  It is a
        standard deviation, not a variance or its logarithm.

    Returns
    -------
    float
        Natural logarithm of the probability density (normalisation included;
        the density is per mas^N).
    """
    if np.any(np.asarray(sigma) < 0) or np.any(np.asarray(jitter) < 0):
        raise ValueError("sigma and jitter must be non-negative")
    residual = np.asarray(data, dtype=float) - np.asarray(model, dtype=float)
    variance = np.asarray(sigma, dtype=float) ** 2 + np.asarray(jitter) ** 2
    residual, variance = np.broadcast_arrays(residual, variance)
    if np.any(variance <= 0):
        raise ValueError("total variance must be positive")
    return float(-0.5 * np.sum(residual**2 / variance + np.log(2 * np.pi * variance)))


# ---------------------------------------------------------------------------
# Self-checks
# ---------------------------------------------------------------------------


def _check(name, error, tolerance):
    """Print the largest absolute error and fail if it exceeds the tolerance."""
    worst = float(np.max(np.abs(error)))
    status = "ok  " if worst <= tolerance else "FAIL"
    print(f"{status} {name}: max error {worst:.2e} (tolerance {tolerance:.0e})")
    if not worst <= tolerance:
        raise AssertionError(name)


def _wrap_deg(angle):
    return np.remainder(angle + 180.0, 360.0) - 180.0


def _integrate_two_bodies(tau, e, i, omega, Omega, mass_fraction):
    """Integrate both bodies numerically, in units a = 1 and n = 1.

    ``tau`` is n (t - T) in radians.  Axes are (East, North, Away), a
    right-handed set.  The initial state at periastron is built from vector
    geometry, not from the Thiele-Innes constants.  Returns arrays of shape
    (len(tau), 3) for the primary and secondary about the barycentre.
    """
    i, omega, Omega = np.radians([i, omega, Omega])
    node = np.array([np.sin(Omega), np.cos(Omega), 0.0])
    # In the sky plane, 90 deg further in position angle than the node.
    beyond = np.array([np.cos(Omega), -np.sin(Omega), 0.0])
    # In the orbital plane, 90 deg after the node; points away from us there.
    in_plane = np.cos(i) * beyond + np.sin(i) * np.array([0.0, 0.0, 1.0])
    peri = np.cos(omega) * node + np.sin(omega) * in_plane
    ahead = -np.sin(omega) * node + np.cos(omega) * in_plane

    r0 = (1.0 - e) * peri
    v0 = np.sqrt((1.0 + e) / (1.0 - e)) * ahead
    b = mass_fraction
    start = np.concatenate([-b * r0, (1 - b) * r0, -b * v0, (1 - b) * v0])

    def rhs(_, state):
        sep = state[3:6] - state[0:3]
        pull = sep / np.dot(sep, sep) ** 1.5
        return np.concatenate([state[6:12], b * pull, -(1 - b) * pull])

    out = np.empty((tau.size, 12))
    for sign in (1.0, -1.0):
        chosen = np.flatnonzero(sign * tau >= 0)
        now, state = 0.0, start
        # Restart at every output time so no value comes from interpolation.
        for k in chosen[np.argsort(sign * tau[chosen])]:
            if tau[k] != now:
                sol = solve_ivp(
                    rhs, (now, tau[k]), state, method="DOP853", rtol=2.5e-14, atol=1e-15
                )
                if not sol.success:
                    raise RuntimeError(sol.message)
                now, state = tau[k], sol.y[:, -1]
            out[k] = state
    return out[:, 0:3], out[:, 3:6]


def _check_kepler():
    ecc_true = np.linspace(-np.pi, np.pi, 20001)
    ecc_true = np.concatenate([ecc_true, [-1e-3, -1e-8, 0.0, 1e-8, 1e-3]])
    for e in (0.0, 0.3, 0.9, 0.95):
        m = ecc_true - e * np.sin(ecc_true)
        _check(f"Kepler round trip, e={e}", solve_kepler(m, e) - ecc_true, 1e-13)


def _check_circular_face_on():
    P, a, T, omega, Omega = 37.0, 12.0, 5.0, 40.0, 110.0
    t = np.linspace(T - 3 * P, T + 4 * P, 701)
    for i, sense in ((0.0, 1.0), (180.0, -1.0)):
        east, north = relative_position(t, P, 0.0, i, omega, Omega, a, T)
        pa = np.radians(Omega + sense * (omega + 360.0 * (t - T) / P))
        _check(
            f"circular face-on (i={i:.0f}), position / a",
            np.hypot(east - a * np.sin(pa), north - a * np.cos(pa)) / a,
            1e-12,
        )


def _check_periastron_and_node():
    P, a, T = 400.0, 25.0, 123.4
    orbits = np.arange(-3, 4)
    for e in (0.0, 0.5, 0.95):
        for i, omega, Omega in ((0.0, 70.0, 200.0), (63.0, 70.0, 200.0),
                                (137.0, 300.0, 15.0)):
            label = f"e={e}, i={i:.0f}"
            si = np.sin(np.radians(i))
            sw = np.sin(np.radians(omega))
            for name, offset, radius in (("periastron", 0.0, 1 - e),
                                         ("apastron", 0.5, 1 + e)):
                t = T + (orbits + offset) * P
                east, north = relative_position(t, P, e, i, omega, Omega, a, T)
                expected = radius * np.sqrt(1.0 - (sw * si) ** 2)
                _check(f"{name} projected distance / a, {label}",
                       np.hypot(east, north) / a - expected, 1e-12)

            # Receding node: true anomaly nu = -omega, position angle = Omega.
            nu = np.radians(_wrap_deg(-omega))
            ecc_an = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2))
            t_node = T + P * (ecc_an - e * np.sin(ecc_an)) / (2 * np.pi)
            east, north = relative_position(t_node, P, e, i, omega, Omega, a, T)
            pa = np.degrees(np.arctan2(east, north))
            _check(f"position angle at receding node (deg), {label}",
                   _wrap_deg(pa - Omega), 1e-9)
            # The node lies in the sky plane, so there is no foreshortening.
            radius = (1 - e**2) / (1 + e * np.cos(nu))
            _check(f"distance / a at receding node, {label}",
                   np.hypot(east, north) / a - radius, 1e-11)


def _check_against_integration():
    P, a, T, B, b = 250.0, 18.0, 30.0, 0.37, 0.12
    # Uneven phases over more than three periods each side, plus points close to
    # periastron where an eccentric orbit moves fastest.
    phases = np.concatenate([
        np.linspace(-3.2, 3.3, 79),
        np.array([-2.001, -1.0, -0.01, -1e-4, 0.0, 1e-4, 0.01, 1.0, 2.999, 3.0]),
    ])
    t = T + phases * P
    tau = 2 * np.pi * (t - T) / P
    orbits = (
        (0.0, 30.0, 0.0, 0.0),
        (0.3, 80.0, 250.0, 130.0),
        (0.7, 120.0, 33.0, 310.0),
        (0.95, 55.0, 145.0, 75.0),
        (0.95, 90.0, 270.0, 190.0),
    )
    for e, i, omega, Omega in orbits:
        r1, r2 = _integrate_two_bodies(tau, e, i, omega, Omega, B)
        label = f"e={e}, i={i:.0f}"
        east, north = relative_position(t, P, e, i, omega, Omega, a, T)
        sep = r2 - r1
        _check(f"Thiele-Innes vs integration / a, {label}",
               np.hypot(east / a - sep[:, 0], north / a - sep[:, 1]), 1e-10)

        # Photocentre and barycentre taken directly from their definitions.
        centre = (1 - b) * r1 + b * r2
        bary = (1 - B) * r1 + B * r2
        d_east, d_north = photocentre_offset(east, north, B, b)
        _check(f"photocentre vs integrated centres / a, {label}",
               np.hypot(d_east / a - (centre - bary)[:, 0],
                        d_north / a - (centre - bary)[:, 1]), 1e-10)


def _check_photocentre():
    east = np.array([3.0, -2.0, 0.5])
    north = np.array([-1.0, 4.0, 7.0])
    for name, B, b, factor in (("equal mass and light", 0.5, 0.5, 0.0),
                               ("dark secondary", 0.4, 0.0, -0.4),
                               ("massless luminous secondary", 0.0, 0.3, 0.3)):
        de, dn = photocentre_offset(east, north, B, b)
        _check(f"photocentre, {name}",
               np.concatenate([de - factor * east, dn - factor * north]), 1e-15)


def _check_barycentre_and_projection():
    t0 = 1000.0
    t = t0 + np.array([-2.0, 0.0, 1.0, 3.5]) * JULIAN_YEAR_DAYS
    years = np.array([-2.0, 0.0, 1.0, 3.5])
    east, north = barycentre_position(t, t0, 1.5, -2.5, 10.0, -4.0)
    _check("barycentre linear motion (mas)",
           np.concatenate([east - (1.5 + 10.0 * years),
                           north - (-2.5 - 4.0 * years)]), 1e-12)

    factor = np.array([0.3, -0.7, 0.9, 0.0])
    parallax = 8.0
    for psi, expected, name in ((0.0, north, "North"), (90.0, east, "East"),
                                (180.0, -north, "minus North"),
                                (270.0, -east, "minus East")):
        w = along_scan(east, north, psi, parallax, factor)
        _check(f"along-scan at psi={psi:.0f} is {name} + parallax term",
               w - (expected + parallax * factor), 1e-12)


def _check_log_density():
    data = np.array([0.1, -0.4, 2.0, 0.7])
    model = np.array([0.0, -0.1, 1.5, 0.9])
    sigma = np.array([0.1, 0.2, 0.3, 0.05])
    for s in (0.0, 0.25):
        expected = np.sum(norm.logpdf(data, model, np.sqrt(sigma**2 + s**2)))
        _check(f"log density vs scipy.stats.norm, s={s}",
               log_density(data, model, sigma, s) - expected, 1e-12)
    _check("log density, single zero residual with unit total variance",
           log_density([0.0], [0.0], [0.6], 0.8) + 0.5 * np.log(2 * np.pi), 1e-14)


def _self_check():
    _check_kepler()
    _check_circular_face_on()
    _check_periastron_and_node()
    _check_against_integration()
    _check_photocentre()
    _check_barycentre_and_projection()
    _check_log_density()
    print("All self-checks passed.")


if __name__ == "__main__":
    _self_check()
