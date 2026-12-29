"""Drifts of a wavefront that never settle, as tables of its modes for a history.

Each builder returns the modes at some times, one row per time and one column per
mode, for a ``WavefrontHistory`` of optixstuff, which a telescope plays.
:func:`random_walk_trajectory` and :func:`creep_trajectory` cover the drift that no
stationary law can express: variance growing in time, and one-sided creep with a fixed
or gamma-distributed rate. :func:`compose_trajectories` sums tables.

A drift that forgets is a ``priorities.Process``, also with modes that are pushed
together (``from_covariance``) or a spectrum with a knee (``from_knee``). It draws a
table with ``sample``, and states the covariance of its values and of their means over
windows::

    times_s = jnp.arange(0.0, 8 * 3600.0, 60.0)
    drift = Process.from_covariance(names, covariance_nm2, memories_s)
    nm = compose_trajectories(
        drift.sample(key, times_s),
        creep_trajectory(rates_nm_per_s, times_s=times_s),
    )
    history = WavefrontHistory(names, times_s, nm, held="linear")
    telescope = Telescope(area_m2, history=history)

With ``held="linear"``, the history distributes each time interval between its two
endpoint samples. For a field linear in the modes this integrates the linear
interpolation of the endpoint intensities. Refine the time grid to check the exposure
average for a particular realization.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils import linalg
from hwoutils.leaves import as_float_leaf, is_traced, require_increasing
from hwoutils.numerics import COARSEST, eps
from hwoutils.precision import like


def _scale_covariance(matrix):
    """Rescale a covariance by an even power of two for its eigensolver.

    Args:
        matrix: Finite real square matrix.

    Returns:
        The scaled matrix and the exponent for restoring its square root.
    """
    info = jnp.finfo(matrix.dtype)
    bits = jnp.abs(matrix).view(np.dtype(f"u{matrix.dtype.itemsize}"))
    subnormal = bits < (1 << info.nmant)
    _, exponent = jnp.frexp(jnp.max(jnp.abs(matrix)))
    # A subnormal matrix has no normal exponent on a flush-to-zero backend.
    exponent = jnp.where(jnp.all(subnormal) & jnp.any(bits != 0), info.minexp, exponent)
    half_exponent = exponent // 2
    unit = jnp.ldexp(matrix, -2 * half_exponent)
    # Recover subnormal entries from their integer counts of the smallest unit.
    units = jnp.copysign(bits.astype(matrix.dtype), matrix)
    restored = jnp.ldexp(units, info.minexp - info.nmant - 2 * half_exponent)
    correction = jnp.where(subnormal, restored - unit, 0)
    return unit + jax.lax.stop_gradient(correction), half_exponent


def _psd_sqrt(matrix):
    """A square root of a symmetric positive-semidefinite matrix.

    An eigendecomposition (``A = V diag(sqrt(max(lambda, 0)))``) rather than a
    Cholesky factorization, so a rank-deficient covariance works: the modal
    statistics that matter here (a screen coupling a few segment modes, a
    covariance clipped to its leading eigenvectors) are routinely singular.

    Args:
        matrix: Symmetric positive-semidefinite ``(m, m)`` array.

    Returns:
        An ``(m, m)`` array ``A`` with ``A A^T`` equal to ``matrix``.
    """
    # Scale before the eigensolver symmetrizes the input or forms its norms.
    unit, exponent = _scale_covariance(matrix)
    eigvals, eigvecs = linalg.eigh(unit)
    return jnp.ldexp(eigvecs * jnp.sqrt(jnp.maximum(eigvals, 0.0)), exponent)


def _covariance_admissible(unit):
    """Check a normalized covariance on the shared decision grid.

    Args:
        unit: Power-of-two-scaled float32 matrix.

    Returns:
        Boolean scalar for symmetry and positive-semidefinite admission.
    """
    tolerance = eps(COARSEST) * jnp.max(jnp.abs(unit))
    delta = jnp.abs(unit - unit.T)
    # At a rounded tie, try the equivalent difference with the tolerance
    # first. Within a factor of two, Sterbenz's lemma makes it exact.
    # Outside that range the original difference cannot round a violation
    # down to the boundary.
    larger = jnp.maximum(jnp.abs(unit), jnp.abs(unit.T))
    opposite_sign = jnp.signbit(unit) != jnp.signbit(unit.T)
    smaller = jnp.minimum(jnp.abs(unit), jnp.abs(unit.T))
    signed_smaller = jnp.where(opposite_sign, -smaller, smaller)
    excess_at_tie = (
        (larger >= tolerance / 2)
        & (larger <= tolerance * 2)
        & (larger - tolerance > signed_smaller)
    )
    symmetric = jnp.all((delta < tolerance) | ((delta == tolerance) & ~excess_at_tie))
    eigvals = linalg.eigvalsh((unit + unit.T) / 2)
    # Each row has m rounded entries: ||delta C||_2 <= m * eps * ||C||_2.
    bound = unit.shape[0] * eps(COARSEST) * jnp.max(jnp.abs(eigvals))
    return symmetric & (eigvals[0] >= -bound)


def _check_covariance(covariance_nm2, name="covariance_nm2"):
    """Check symmetry and positive semidefiniteness relative to the matrix scale.

    Host inputs are normalized before narrowing to the same decision grid
    used by eager and traced arrays.

    Args:
        covariance_nm2: Candidate real, finite ``(m, m)`` covariance.
        name: Argument name to quote in the error message.

    Returns:
        The covariance at its working precision.

    Raises:
        ValueError: If the matrix is empty, nonsquare, nonfinite, asymmetric,
            or has a materially negative eigenvalue.
    """
    dynamic = any(isinstance(x, jax.Array) for x in jax.tree.leaves(covariance_nm2))
    xp = jnp if dynamic else np
    values = xp.asarray(covariance_nm2)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not values.size:
        raise ValueError(
            f"{name} must be nonempty and square (m, m), got {values.shape}"
        )
    if xp.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    message = f"{name} must be finite, symmetric and positive semidefinite"
    if dynamic:
        values = jax.lax.stop_gradient(as_float_leaf(values))
        finite = jnp.isfinite(values)
        unit, _ = _scale_covariance(jnp.where(finite, values, 0))
        valid = jnp.all(finite) & _covariance_admissible(unit.astype(COARSEST))
        if is_traced(valid):
            return eqx.error_if(as_float_leaf(covariance_nm2), ~valid, message)
        if not valid:
            raise ValueError(message)
        return as_float_leaf(covariance_nm2)

    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(message)
    _, exponent = np.frexp(np.max(np.abs(values)))
    unit = np.ldexp(values, -2 * (exponent // 2)).astype(COARSEST)
    with jax.ensure_compile_time_eval():
        if not _covariance_admissible(jnp.asarray(unit)):
            raise ValueError(message)
        return as_float_leaf(covariance_nm2)


def random_walk_trajectory(diffusion_nm2_per_s, *, key, times_s, start_nm=None):
    """Non-stationary random-walk drift: variance growing linearly in time.

    Correlated Brownian increments, so the coefficient covariance at elapsed
    time ``t`` is ``diffusion_nm2_per_s * t`` and grows without bound. This is
    the regime no stationary process can represent, and it is what an
    uncontrolled thermal or mechanical mode looks like between corrections.

    The wavefront-control literature usually quotes drift as an rms per
    control iteration (``sigma`` per ``sqrt(iteration)``); that maps here as
    ``diffusion = sigma^2 / dt_iteration``.

    Args:
        diffusion_nm2_per_s: ``(m, m)`` real symmetric positive-semidefinite
            covariance of the increment PER SECOND, in nm^2/s.
        key: A JAX PRNG key freezing the realization.
        times_s: Strictly ascending sample times in seconds, shape ``(t,)``.
        start_nm: Coefficients at the first sample time, shape ``(m,)``.
            Default ``None``, meaning start at the origin (the walk then
            carries the drift SINCE the reference state, which is what a
            residual after a dark-hole dig is).

    Returns:
        The mode-coefficient trajectory in nm, shape ``(t, m)``.

    Raises:
        ValueError: If the diffusion or the time grid fail validation.
    """
    diffusion = _check_covariance(diffusion_nm2_per_s, name="diffusion_nm2_per_s")
    n_modes = diffusion.shape[0]
    times = require_increasing("times_s", times_s)
    origin = (
        jnp.zeros(n_modes, dtype=diffusion.dtype)
        if start_nm is None
        else like(start_nm, diffusion)
    )
    if times.size == 1:
        # Keep the checked diffusion in the traced result even without a draw.
        origin = eqx.error_if(
            origin, ~jnp.all(jnp.isfinite(diffusion)), "diffusion must be finite"
        )
        return jnp.broadcast_to(origin, (1, n_modes))

    factor = _psd_sqrt(diffusion)
    steps_s = like(np.diff(times), diffusion)
    noise = jax.random.normal(key, (times.size - 1, n_modes), dtype=diffusion.dtype)
    increments = jnp.sqrt(steps_s)[:, None] * (noise @ factor.T)
    walk = jnp.concatenate(
        [
            jnp.zeros((1, n_modes), dtype=diffusion.dtype),
            jnp.cumsum(increments, axis=0),
        ],
        axis=0,
    )
    return walk + origin


def creep_trajectory(rates_nm_per_s, *, times_s, key=None, rate_shape=None):
    """One-sided linear creep, optionally with a drawn rate.

    A deterministic ramp ``eps_k(t) = rate_k (t - t_0)`` -- the slow,
    monotone component of measured observatory drift, which sits alongside a
    faster stationary component rather than replacing it (compose the two with
    :func:`compose_trajectories`).

    With ``rate_shape`` the per-mode rate is drawn from a gamma distribution
    of that shape scaled to the requested mean, which keeps the sign of
    ``rates_nm_per_s`` in EVERY realization: the creep is one-sided, and the
    coefficients are skewed by ``2 / sqrt(rate_shape)`` in its direction
    rather than Gaussian. Large ``rate_shape`` recovers the deterministic ramp.
    Rates are drawn independently per mode.

    Args:
        rates_nm_per_s: Per-mode creep rate in nm/s, shape ``(m,)``. Its sign
            sets the direction of the creep.
        times_s: Strictly ascending sample times in seconds, shape ``(t,)``.
            Elapsed time is measured from the FIRST sample, so the trajectory
            starts at zero.
        key: A JAX PRNG key, required when ``rate_shape`` is set.
        rate_shape: Gamma shape parameter for the drawn rate. Default
            ``None`` gives a deterministic rate. Positive infinity gives the
            same ramp since the rate variance is the squared mean divided by
            the shape.

    Returns:
        The mode-coefficient trajectory in nm, shape ``(t, m)``.

    Raises:
        ValueError: If rates are not a vector, times are invalid, ``rate_shape`` is
            set without a ``key``, or if it is not strictly positive. Under
            compilation a bad ``rate_shape`` raises a RuntimeError instead.
    """
    times = require_increasing("times_s", times_s)
    rates = as_float_leaf(rates_nm_per_s)
    if rates.ndim != 1:
        raise ValueError(f"rates_nm_per_s must be 1D (m,), got {rates.shape}")
    if rate_shape is not None:
        if key is None:
            raise ValueError("rate_shape needs a key: the drawn rate is random")
        shape = like(rate_shape, rates)
        if shape.ndim:
            raise ValueError("rate_shape must be a scalar")
        if is_traced(shape):
            shape = eqx.error_if(shape, ~(shape > 0), "rate_shape must be positive")
        elif not shape > 0:
            raise ValueError(f"rate_shape must be positive, got {rate_shape}")
        fixed = jnp.isposinf(shape)
        finite = jnp.where(fixed, 1.0, shape)
        gamma = jax.random.gamma(key, finite, shape=rates.shape, dtype=rates.dtype)
        rates = rates * jnp.where(fixed, 1.0, gamma / finite)
    elapsed_s = like(times - times[0], rates)
    return elapsed_s[:, None] * rates


def compose_trajectories(*eps_tables):
    """Sum trajectories sampled on a shared time grid into one table.

    Drift is a sum of regimes -- a fast stationary component, a slow creep, a
    random walk between corrections -- and a history plays ONE table of the
    modes. Adding the tables is exact, because the modes themselves add.

    Args:
        *eps_tables: Trajectories of identical shape ``(t, m)``, all sampled
            on the same ``times_s``.

    Returns:
        Their sum, shape ``(t, m)``.

    Raises:
        ValueError: If no table is given or the shapes disagree.
    """
    if not eps_tables:
        raise ValueError("compose_trajectories needs at least one trajectory")
    shapes = {jnp.asarray(table).shape for table in eps_tables}
    if len(shapes) != 1:
        raise ValueError(
            f"every trajectory must have the same shape (t, m), got {sorted(shapes)}; "
            "build them on one shared times_s"
        )
    return sum(jnp.asarray(table) for table in eps_tables)
