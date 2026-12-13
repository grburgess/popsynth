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


def _build_envelope(func, xmax, n_bins, points_per_bin, n_refine, safety):
    """
    Piecewise-constant upper bound of ``func`` on ``n_bins`` equal bins of
    [0, xmax]. Per bin: the max of a dense grid (edges included), then a
    bounded local maximisation that zooms a grid around the best point
    ``n_refine`` times (staying inside the bin), then times ``safety``.
    """
    edges = np.linspace(0.0, xmax, n_bins + 1)
    width = edges[1] - edges[0]
    t = np.linspace(0.0, 1.0, points_per_bin)
    x = edges[:-1, None] + width * t[None, :]
    y = _eval(func, x.ravel()).reshape(x.shape)
    best_y = y.max(axis=1)
    best_x = x[np.arange(n_bins), y.argmax(axis=1)]
    h = width / (points_per_bin - 1)
    for _ in range(n_refine):
        lo = np.maximum(best_x - h, edges[:-1])
        hi = np.minimum(best_x + h, edges[1:])
        xr = lo[:, None] + (hi - lo)[:, None] * t[None, :]
        yr = _eval(func, xr.ravel()).reshape(xr.shape)
        idx = yr.argmax(axis=1)
        better = yr[np.arange(n_bins), idx] > best_y
        best_y = np.where(better, yr[np.arange(n_bins), idx], best_y)
        best_x = np.where(better, xr[np.arange(n_bins), idx], best_x)
        h = 2.0 * h / (points_per_bin - 1)
    mean_y = y.mean(axis=1)
    return edges, best_y * safety, float(np.sum(mean_y) * width)


def envelope_rejection_sample(
    size,
    func,
    xmax,
    rng=None,
    n_bins=256,
    batch=None,
    max_restarts=20,
    _envelope_scale=None,
    _guard=True,
):
    """
    Exact, vectorised accept/reject sampling of the density ``func`` on
    [0, xmax] under a piecewise-constant (histogram) envelope.

    Envelope: per bin, the maximum of ``func`` on a dense grid (17 points,
    edges included) refined by a bounded local maximisation around the best
    point, times a safety factor of 1.1. The grid plus refinement finds the
    bin maximum to high precision for smooth densities; the 10 % margin
    covers what remains (curvature between refinement points, a second
    local maximum inside one bin) so the envelope dominates ``func``.
    Bins where ``func`` is 0 at every evaluated point get height 0.

    Sampling: a bin is chosen with probability proportional to its mass
    (height x width), r is uniform in the bin, u ~ U(0, 1), and r is
    accepted if u * env(r) < func(r). Wherever env >= func this is textbook
    rejection sampling, so accepted r are distributed exactly as func.

    Guard: every proposal is checked for func(r) > env(r). A violation means
    the envelope did not dominate there, so samples accepted so far were
    drawn from min(func, env) rather than func. The violated bin is raised
    to func(r) x safety, ALL samples drawn so far are discarded, and the
    draw restarts from scratch with the larger envelope. Discarding keeps
    the output exact: the returned samples all come from one run whose
    envelope was never seen to be violated; never mixing samples from a
    biased (too-low) envelope with the corrected one. RuntimeError after
    ``max_restarts`` restarts.

    ``_envelope_scale`` (array of n_bins or callable of bin centres) and
    ``_guard=False`` are test-only hooks to force a too-low envelope and
    show that the statistical checks detect it.

    :returns: (samples, stats) with stats keys proposals, accepted,
        violations, restarts, acceptance (of the final run)
    """
    rng = np.random.default_rng() if rng is None else rng
    safety = 1.1
    edges, heights, mass_est = _build_envelope(
        func, xmax, n_bins, points_per_bin=17, n_refine=4, safety=safety
    )
    width = edges[1] - edges[0]
    if _envelope_scale is not None:
        centres = 0.5 * (edges[:-1] + edges[1:])
        scale = (
            _envelope_scale(centres)
            if callable(_envelope_scale)
            else np.asarray(_envelope_scale)
        )
        heights = heights * scale

    total_proposals = 0
    violations = 0
    restarts = 0

    while True:
        cdf = np.cumsum(heights)
        env_mass = cdf[-1] * width
        acc_est = min(max(mass_est / env_mass, 1e-3), 1.0)
        out = []
        n_acc = 0
        proposals = 0
        violated = False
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
            if _guard:
                bad = f > env
                if np.any(bad):
                    violations += int(bad.sum())
                    np.maximum.at(heights, k[bad], f[bad] * safety)
                    violated = True
                    break
            acc = r[u * env < f]
            out.append(acc)
            n_acc += acc.size
        total_proposals += proposals
        if not violated:
            break
        restarts += 1
        if restarts > max_restarts:
            raise RuntimeError(
                f"envelope violated after {max_restarts} restarts"
            )

    samples = np.concatenate(out)[:size]
    stats = dict(
        proposals=total_proposals,
        accepted=size,
        violations=violations,
        restarts=restarts,
        acceptance=size / proposals,
    )
    return samples, stats
