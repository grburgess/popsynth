# from numba import jit, njit, prange, float64
import numpy as np


# @jit(parallel=False, forceobj=True)
def rejection_sample(size, ymax, xmax, func, rng=None):
    """
    Rejection sample ``func`` up to ``ymax`` and ``xmax``.

    :param size: Number of samples
    :param ymax: Maximum value of y
    :param xmax: Maximum value of x
    :param func: Function
    :param rng: numpy Generator (default: unseeded)
    """

    rng = np.random.default_rng() if rng is None else rng

    r_out = np.zeros(size)

    for i in range(size):

        while True:

            # get am rvs from 0 to the max of the function

            y = rng.uniform(low=0, high=ymax)

            # get an rvs from 0 to the maximum distance

            r = rng.uniform(low=0, high=xmax)

            # compare them

            if y < func(r):
                r_out[i] = r
                break

    return r_out


def _eval(func, x):
    """``func`` at the points ``x`` as a float64 array of x's shape; a
    density that returns a scalar (a constant dN/dV in flat space) is
    broadcast."""
    return np.broadcast_to(np.asarray(func(x), dtype=np.float64), x.shape)


# relative floating-point error allowed in one evaluation of the density
# (and in the arithmetic of the bound); the envelope is raised by it
_RTOL = 1e-12

_GOLDEN = 0.5 * (np.sqrt(5.0) - 1.0)


def _mode_bound(func, a, b, n_iter):
    """
    Upper bound of ``func`` on each bracket [a, b] (arrays), assuming
    ``func`` is unimodal (or monotone) there. Golden-section maximisation
    shrinks every bracket by 0.618 per step while keeping the maximiser
    inside it; on the final bracket [a, b] with best interior point c the
    bound is max(U, f(a), f(b)),
    U = f(c) + max(0, s1 (b - c), s2 (c - a)),
    s1 = (f(c) - f(a)) / (c - a),  s2 = (f(c) - f(b)) / (b - c).
    If f is concave on [a, b], f lies below the extension of any chord
    outside the chord's interval, so f <= U on [a, b]; if f is convex
    there, f <= max(f(a), f(b)).
    """
    c = b - _GOLDEN * (b - a)
    d = a + _GOLDEN * (b - a)
    fc, fd = _eval(func, c), _eval(func, d)
    for _ in range(n_iter):
        left = fc >= fd  # maximiser in [a, d]
        b = np.where(left, d, b)
        a = np.where(left, a, c)
        c, d = np.where(left, b - _GOLDEN * (b - a), d), np.where(
            left, c, a + _GOLDEN * (b - a)
        )
        new = np.where(left, c, d)
        fnew = _eval(func, new)
        fc, fd = np.where(left, fnew, fd), np.where(left, fc, fnew)
    fa, fb = _eval(func, a), _eval(func, b)
    best = fc >= fd
    x = np.where(best, c, d)
    fx = np.where(best, fc, fd)
    s1 = (fx - fa) / (x - a)
    s2 = (fx - fb) / (b - x)
    u = fx + np.maximum(0.0, np.maximum(s1 * (b - x), s2 * (x - a)))
    return np.maximum(u, np.maximum(fa, fb))


def _build_envelope(func, xmax, n_bins, cells_per_bin, n_golden=20):
    """
    Piecewise-constant upper bound of ``func`` on ``n_bins`` equal bins of
    [0, xmax], proven under the assumption stated in
    ``envelope_rejection_sample``.

    f is evaluated on the grid x_0..x_M (M = n_bins * cells_per_bin,
    spacing h). Every cell [x_j, x_j+1] is bounded by max(f(x_j), f(x_j+1))
    (exact when f is monotone on the cell or has only a minimum in it).
    A cell can hold an interior maximum only next to a discrete local
    maximum x_i of the grid (f(x_i) >= its neighbours); f is then unimodal
    on [x_i-1, x_i+1] and the two cells of that bracket are also bounded
    by ``_mode_bound``. Bin height = max over its cells, times (1 + _RTOL).
    """
    m = n_bins * cells_per_bin
    x = np.linspace(0.0, xmax, m + 1)
    g = _eval(func, x)
    d = np.diff(g)
    # runtime check of the assumption: three consecutive differences of
    # alternating sign (+-+ or -+-) put two turning points within 3h
    floor = _RTOL * np.max(np.abs(g))
    s = np.where(np.abs(d) > floor, np.sign(d), 0.0)
    alt = (s[:-2] * s[1:-1] < 0) & (s[1:-1] * s[2:] < 0)
    if np.any(alt):
        j = int(np.argmax(alt))
        raise RuntimeError(
            f"envelope assumption failed: two turning points of the density "
            f"within 3 grid cells near r={x[j + 1]:.6g} "
            f"(bin {(j + 1) // cells_per_bin}); increase n_bins"
        )
    cell = np.maximum(g[:-1], g[1:])
    gl = np.concatenate([[-np.inf], g[:-1]])
    gr = np.concatenate([g[1:], [-np.inf]])
    i = np.flatnonzero((g >= gl) & (g >= gr))
    lo, hi = np.maximum(i - 1, 0), np.minimum(i + 1, m)
    bound = _mode_bound(func, x[lo], x[hi], n_golden)
    # bracket of x_i covers cells i-1 (if i > 0) and i (if i < m)
    np.maximum.at(cell, i[i > 0] - 1, bound[i > 0])
    np.maximum.at(cell, i[i < m], bound[i < m])
    heights = cell.reshape(n_bins, cells_per_bin).max(axis=1) * (1.0 + _RTOL)
    edges = x[::cells_per_bin]
    mass_est = float(np.sum(0.5 * (g[:-1] + g[1:])) * (x[1] - x[0]))
    return edges, heights, mass_est


def envelope_rejection_sample(
    size,
    func,
    xmax,
    rng=None,
    n_bins=256,
    batch=None,
    _envelope_scale=None,
    _raise_on_violation=True,
):
    """
    Exact, vectorised accept/reject sampling of the density ``func`` on
    [0, xmax] under a piecewise-constant (histogram) envelope that provably
    bounds ``func``.

    Assumption (a black-box callable cannot be bounded without one): f is
    non-negative and continuous on [0, xmax]; distinct turning points
    (local extrema) of f are more than 3h apart, h = xmax / (16 n_bins);
    and f is either concave or convex on each final golden-section bracket
    around a local maximum (width ~1e-4 h; violated only by an inflection
    point inside that bracket). Smooth densities with finitely many,
    separated turning points satisfy it. The grid check below raises when
    the evaluated grid shows two turning points within 3h.

    Envelope (see ``_build_envelope``): on the grid, a cell where f is
    monotone is bounded by its higher edge value; a cell next to a grid
    local maximum is bounded by golden-section maximisation on the bracket
    of the two neighbouring grid points plus a chord-extension tolerance
    that is a bound under local concavity/convexity. Each bin height is
    the max over its 16 cells, raised by a relative 1e-12 for rounding.

    Sampling: a bin is chosen with probability proportional to its mass
    (height x width), r is uniform in the bin, u ~ U(0, 1), and r is
    accepted if u * env(r) < func(r). With env >= func this is textbook
    rejection sampling, so accepted r are distributed exactly as func.

    There is no restart: conditioning a draw on "no violation seen" would
    bias it. Every proposal is still checked; func(r) > env(r) means the
    assumption failed, and RuntimeError is raised naming the bin.

    ``_envelope_scale`` (array of n_bins or callable of bin centres) and
    ``_raise_on_violation=False`` are test-only hooks to force a too-low
    envelope and show that the statistical checks detect it.

    :returns: (samples, stats) with stats keys proposals, accepted,
        violations, acceptance
    """
    rng = np.random.default_rng() if rng is None else rng
    edges, heights, mass_est = _build_envelope(func, xmax, n_bins, 16)
    width = edges[1] - edges[0]
    if _envelope_scale is not None:
        centres = 0.5 * (edges[:-1] + edges[1:])
        scale = (
            _envelope_scale(centres)
            if callable(_envelope_scale)
            else np.asarray(_envelope_scale)
        )
        heights = heights * scale

    cdf = np.cumsum(heights)
    env_mass = cdf[-1] * width
    acc_est = min(max(mass_est / env_mass, 1e-3), 1.0)
    out = []
    n_acc = 0
    proposals = 0
    violations = 0
    while n_acc < size:
        remaining = size - n_acc
        n = batch if batch is not None else int(1.2 * remaining / acc_est) + 64
        k = np.searchsorted(cdf, rng.random(n) * cdf[-1], side="right")
        k = np.minimum(k, n_bins - 1)
        r = edges[k] + width * rng.random(n)
        u = rng.random(n)
        f = _eval(func, r)
        env = heights[k]
        proposals += n
        bad = f > env
        if np.any(bad):
            violations += int(np.sum(bad))
            if _raise_on_violation:
                b = int(k[bad][0])
                raise RuntimeError(
                    f"density exceeds the envelope in bin {b} "
                    f"[{edges[b]:.6g}, {edges[b + 1]:.6g}]: the envelope "
                    f"assumption failed"
                )
        acc = r[u * env < f]
        out.append(acc)
        n_acc += acc.size

    samples = np.concatenate(out)[:size]
    stats = dict(
        proposals=proposals,
        accepted=size,
        violations=violations,
        acceptance=size / proposals,
    )
    return samples, stats
