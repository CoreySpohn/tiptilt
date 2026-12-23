"""Drifts of a wavefront: random paths of its modes, as tables for a history.

Each builder returns the modes at some times, one row per time and one column per
mode, for a ``WavefrontHistory`` of optixstuff, which a telescope plays:

:func:`ou_trajectory` is the exact stationary process with a covariance between the
modes (per-mode Ornstein-Uhlenbeck, autocorrelation exactly ``exp(-lag/tau_k)`` at
every step size). ``SpeckleProcess.draw`` of physicaloptix draws a stationary path
from any spectrum, with modes that do not know of each other. It is a sum of lines,
which revives at long lags, so the exact process is the right choice wherever these
matter. :func:`random_walk_trajectory` and :func:`creep_trajectory` cover the
non-stationary drift that no stationary spectrum can express -- variance growing in
time, and one-sided creep with a skewed marginal -- and
:func:`compose_trajectories` sums them into one table::

    times_s = jnp.arange(0.0, 8 * 3600.0, 60.0)
    nm = compose_trajectories(
        ou_trajectory(covariance_nm2, timescales_s, key=key, times_s=times_s),
        creep_trajectory(rates_nm_per_s, times_s=times_s),
    )
    history = WavefrontHistory(names, times_s, nm, held="linear")
    telescope = Telescope(area_m2, history=history)

Between two samples the history puts the light on a line. It is right on average at
any step, and ``SpeckleProcess.draw`` says how fine the times have to be for one
exposure.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils import linalg
from hwoutils.leaves import as_float_leaf, is_traced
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


def _check_timescales(timescales_s, n_modes):
    """Broadcast per-mode decorrelation timescales to ``(m,)`` and validate.

    Args:
        timescales_s: Scalar (shared by every mode) or ``(m,)`` timescales.
        n_modes: The number of modes the covariance carries.

    Returns:
        The timescales as a numpy array of shape ``(m,)``.

    Raises:
        ValueError: If the shape disagrees with ``n_modes`` or any timescale is
            not strictly positive.
    """
    tau = np.atleast_1d(np.asarray(timescales_s, dtype=float))
    if tau.size == 1:
        tau = np.full(n_modes, float(tau[0]))
    if tau.shape != (n_modes,):
        raise ValueError(
            f"timescales_s has shape {tau.shape}; expected a scalar or "
            f"({n_modes},) to match the covariance"
        )
    if not np.all(tau > 0.0):
        raise ValueError("timescales_s must be positive")
    return tau


def _check_times(times_s):
    """Validate a sample-time grid and return it as a numpy array.

    Args:
        times_s: Candidate sample times, shape ``(t,)``.

    Returns:
        The times as a numpy array.

    Raises:
        ValueError: If they are not 1D, empty, or not strictly ascending.
    """
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError(f"times_s must be a non-empty 1D array, got {times.shape}")
    if times.size > 1 and not np.all(np.diff(times) > 0.0):
        raise ValueError("times_s must be strictly ascending")
    return times


def ou_covariance(covariance_nm2, timescales_s):
    """The equal-time modal covariance an OU trajectory actually realizes.

    Per-mode timescales and cross-mode correlation cannot both be imposed
    freely: two processes with different spectra cannot be perfectly
    correlated. Driving the modes with a common white noise of covariance
    ``C`` gives the stationary covariance ``C * O`` (elementwise), where

        O_kl = 2 sqrt(tau_k tau_l) / (tau_k + tau_l)

    is the overlap of the two Lorentzian spectra. The DIAGONAL is untouched
    (``O_kk = 1``), so every mode has exactly the requested variance and
    exactly the autocorrelation ``exp(-lag/tau_k)``; only the cross terms are
    damped, by how far apart the two timescales are (a decade of separation
    keeps 57 percent of the correlation, two decades 20 percent). ``O`` is a
    Gram matrix, so the product stays positive semidefinite (Schur) and the
    process is drawable.

    Use this wherever the realized covariance matters -- a PASTIS budget, a
    moment oracle, a mode-allocation inversion -- rather than assuming the
    trajectory delivers ``covariance_nm2`` itself.

    Args:
        covariance_nm2: Driving ``(m, m)`` modal covariance in nm^2.
        timescales_s: Per-mode decorrelation timescale, scalar or ``(m,)``.

    Returns:
        The realized ``(m, m)`` equal-time covariance in nm^2.

    Raises:
        ValueError: If the covariance or the timescales fail validation.
    """
    covariance = _check_covariance(covariance_nm2)
    tau = _check_timescales(timescales_s, covariance.shape[0])
    return _stationary_ou_covariance(covariance, tau)


def _stationary_ou_covariance(covariance, tau):
    """Apply the Lorentzian spectral overlap to the driving covariance.

    Args:
        covariance: Checked driving covariance in squared coefficient units.
        tau: Validated per-mode decorrelation timescales in seconds.

    Returns:
        Stationary covariance at the working precision of the driven modes.
    """
    roots = np.sqrt(tau)
    root_ratio = np.minimum(roots[:, None], roots) / np.maximum(roots[:, None], roots)
    overlap = like(2.0 * root_ratio / (1.0 + root_ratio**2), covariance)
    # Preserve subnormal entries at unit overlap even on a flush-to-zero backend.
    return jnp.where(overlap == 1.0, covariance, covariance * overlap)


def _ou_innovation(sigma, inverse_tau):
    """Build the innovation-covariance map for one stationary OU process.

    Returns a function of the step length, closing over the stationary
    covariance and the per-mode rates so a scan can reuse it. The factor is
    written with ``expm1`` because ``1 - a_k a_l`` cancels to nothing for a
    step much shorter than the timescales, which is exactly the regime a fine
    time grid sits in.

    Args:
        sigma: Stationary ``(m, m)`` covariance (already overlap-damped).
        inverse_tau: Per-mode rates ``1 / tau``, shape ``(m,)``.

    Returns:
        A callable mapping a step length in seconds to the ``(m, m)``
        innovation covariance.
    """
    pair_rate = inverse_tau[:, None] + inverse_tau[None, :]

    def innovation(step_s):
        return sigma * -jnp.expm1(-step_s * pair_rate)

    return innovation


def ou_lag_covariance(covariance_nm2, timescales_s, lag_s):
    """The two-time modal covariance ``Cov[eps(t), eps(t + lag)]``.

    Column ``l`` of the equal-time covariance decayed by that mode's own
    factor, ``Sigma_kl exp(-lag / tau_l)`` -- equivalently
    ``ou_covariance(...) @ diag(rho)``. It is NOT symmetric when the modes
    carry different timescales and the covariance is not diagonal, which is
    the whole content of the per-mode generalization: how correlated mode
    ``k`` now is with mode ``l`` later depends on which of the two is doing
    the waiting.

    This is the object the two-time variance forms consume, so a closed-form
    prediction and this generator can be evaluated against the same matrix
    instead of against two separately-derived ones. Do not symmetrize it: a
    symmetric surrogate describes a different process.

    Args:
        covariance_nm2: Driving ``(m, m)`` modal covariance in nm^2.
        timescales_s: Per-mode decorrelation timescale, scalar or ``(m,)``.
        lag_s: Lag in seconds. Negative lags give the transpose.

    Returns:
        The ``(m, m)`` lag covariance in nm^2, in the convention
        ``result[k, l] = Cov[eps_k(t), eps_l(t + lag_s)]``.

    Raises:
        ValueError: If the covariance or the timescales fail validation.
    """
    covariance = _check_covariance(covariance_nm2)
    tau = _check_timescales(timescales_s, covariance.shape[0])
    sigma = _stationary_ou_covariance(covariance, tau)
    lag = like(lag_s, sigma)
    decay = jnp.exp(-jnp.abs(lag) / like(tau, sigma))
    return jnp.where(lag >= 0.0, sigma * decay[None, :], sigma * decay[:, None])


def ou_trajectory(covariance_nm2, timescales_s, *, key, times_s):
    """Exact stationary drift trajectory with per-mode decorrelation times.

    Each mode is an Ornstein-Uhlenbeck process,
    ``d eps_k = -eps_k dt / tau_k + noise``, driven by a white noise with
    cross-mode covariance ``covariance_nm2``, sampled by its EXACT discrete
    transition (the AR(1) update ``eps <- a eps + L z`` with
    ``a_k = exp(-dt/tau_k)`` and ``L L^T = Sigma * (1 - a a^T)``). There is no
    time-discretization error at any step size, uniform or not, and the first
    sample is drawn from the stationary distribution, so there is no burn-in.

    This is the trajectory to reach for whenever long lags matter. A finite
    sum of cosines, as ``SpeckleProcess.draw`` of physicaloptix has, is a
    line spectrum, which is almost-periodic: past a few decorrelation times its
    kernel stops decaying and wanders, so decorrelation-limited quantities
    (post-processing floors at long lags, multi-epoch scheduling gains) inherit
    an artifact. The OU kernel is ``exp(-lag/tau_k)`` at every lag, by
    construction. Being exactly Gaussian, it also needs no renormalization and
    carries no excess kurtosis.

    The realized equal-time covariance is :func:`ou_covariance`, NOT
    ``covariance_nm2`` itself, whenever the timescales differ across modes;
    the diagonal is exact either way, and :func:`ou_lag_covariance` gives the
    two-time law. That damping is what makes the process well posed rather
    than a limitation of this implementation: a covariance and a set of
    per-mode timescales are not a free pair, because a stationary AR(1)
    requires the innovation covariance ``Sigma - D_a Sigma D_a`` to stay
    positive semidefinite. Imposing an arbitrary covariance exactly while
    giving the modes different timescales violates that for most inputs (it
    is not a process at all), whereas deriving the damping from the
    timescales satisfies it by construction, for every covariance and every
    step size.

    Args:
        covariance_nm2: Driving ``(m, m)`` real symmetric positive-semidefinite
            modal covariance in nm^2 (equal to the realized covariance when
            every mode shares one timescale).
        timescales_s: Per-mode decorrelation timescale in seconds, a scalar
            (shared) or shape ``(m,)``. This is the ``1/e`` time of the modal
            autocorrelation, ``tau = 1 / (2 pi f_knee)`` against a Lorentzian
            knee frequency.
        key: A JAX PRNG key freezing the realization.
        times_s: Strictly ascending sample times in seconds, shape ``(t,)``.
            A non-uniform grid is exact too, at the cost of one matrix square
            root per step (``(t, m, m)`` of work, versus one factorization
            reused by a uniform grid).

    Returns:
        The mode-coefficient trajectory in nm, shape ``(t, m)``, ready to pass
        to a ``WavefrontHistory`` alongside ``times_s``.

    Raises:
        ValueError: If the covariance, the timescales, or the time grid fail
            validation.
    """
    covariance = _check_covariance(covariance_nm2)
    n_modes = covariance.shape[0]
    tau = _check_timescales(timescales_s, n_modes)
    times = _check_times(times_s)

    sigma = _stationary_ou_covariance(covariance, tau)
    inverse_tau = like(1.0 / tau, sigma)
    noise = jax.random.normal(key, (times.size, n_modes), dtype=sigma.dtype)
    start = _psd_sqrt(sigma) @ noise[0]
    if times.size == 1:
        return start[None, :]

    # Reuse a factor only for identical host intervals. Near-uniform grids
    # retain their actual gaps without a precision-dependent uniformity test.
    gaps, indices = np.unique(np.diff(times), return_inverse=True)
    steps_s = like(gaps, sigma)
    indices = jnp.asarray(indices, dtype=jnp.int32)
    decays = jnp.exp(-steps_s[:, None] * inverse_tau)
    innovation = _ou_innovation(sigma, inverse_tau)
    lowers = jax.vmap(lambda dt: _psd_sqrt(innovation(dt)))(steps_s)

    def advance(eps, xs):
        index, z = xs
        moved = decays[index] * eps + lowers[index] @ z
        return moved, moved

    _, moved = jax.lax.scan(advance, start, (indices, noise[1:]))
    return jnp.concatenate([start[None, :], moved], axis=0)


def random_walk_trajectory(diffusion_nm2_per_s, *, key, times_s, start_nm=None):
    """Non-stationary random-walk drift: variance growing linearly in time.

    Correlated Brownian increments, so the coefficient covariance at elapsed
    time ``t`` is ``diffusion_nm2_per_s * t`` and grows without bound. This is
    the regime no stationary synthesis can represent -- a finite cosine sum has
    bounded, time-constant variance by construction -- and it is what an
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
    times = _check_times(times_s)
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
    resulting coefficient marginal is skewed by ``2 / sqrt(rate_shape)``
    rather than Gaussian. That is the knob for the modal-skewness row of the
    speckle-statistics ledger, where the heterodyne variance term responds
    linearly to modal skewness and a symmetric process cannot probe it. Large
    ``rate_shape`` recovers the deterministic ramp. Rates are drawn
    independently per mode.

    Args:
        rates_nm_per_s: Per-mode creep rate in nm/s, shape ``(m,)``. Its sign
            sets the direction of the creep.
        times_s: Strictly ascending sample times in seconds, shape ``(t,)``.
            Elapsed time is measured from the FIRST sample, so the trajectory
            starts at zero.
        key: A JAX PRNG key, required when ``rate_shape`` is set.
        rate_shape: Gamma shape parameter for the drawn rate. Default
            ``None``, a deterministic rate.

    Returns:
        The mode-coefficient trajectory in nm, shape ``(t, m)``.

    Raises:
        ValueError: If the time grid fails validation, if ``rate_shape`` is
            set without a ``key``, or if it is not strictly positive.
    """
    times = _check_times(times_s)
    rates = as_float_leaf(rates_nm_per_s)
    if rates.ndim != 1:
        raise ValueError(f"rates_nm_per_s must be 1D (m,), got {rates.shape}")
    if rate_shape is not None:
        if key is None:
            raise ValueError("rate_shape needs a key: the drawn rate is random")
        if not float(rate_shape) > 0.0:
            raise ValueError(f"rate_shape must be positive, got {rate_shape}")
        gamma = jax.random.gamma(
            key, float(rate_shape), shape=rates.shape, dtype=rates.dtype
        )
        rates = rates * gamma / float(rate_shape)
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
