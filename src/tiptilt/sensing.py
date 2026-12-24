"""Focal-plane wavefront sensing: pairwise-probe electric-field estimation.

A coronagraph detector measures intensity, not the complex focal field the
control loop needs. Pairwise probing recovers the field by applying equal
positive and negative deformable-mirror probes: the difference image cancels
the quadratic terms and the unknown incoherent bias, leaving the linear
cross-term ``dI_j = 4 Re{conj(E) p_j}`` (Give'on 2011, Groff 2016). Stacking a
few probes with independent quadratures and solving the per-pixel least squares
gives the complex field, replacing the ``jax.jacfwd``-on-truth shortcut that a
real system cannot take.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_complex_leaf, as_float_leaf
from hwoutils.precision import require_float64
from physicaloptix import ModeBasis


def probe_set(basis, *, amplitude_nm, light, n_probes=3, seed=0):
    """Deformable-mirror probe commands for pairwise field estimation.

    Each probe is a fixed pseudo-random combination of the deformable mirror's
    modes, scaled so its wavefront error is ``amplitude_nm`` RMS. A random
    combination of the band-limited control modes spreads the probe field over
    the whole controllable region, and several probes give the per-pixel
    quadrature diversity the batch solve needs (``n_probes >= 2``, three or more
    to condition the inverse). This is the simplest probe that covers an annular
    dark hole uniformly; localized sinc probes (Give'on 2011) are a later
    signal-to-noise refinement.

    Args:
        basis: The deformable mirror's ``ModeBasis`` (its ``B`` sets the OPD
            scale of a unit coefficient).
        amplitude_nm: Per-probe RMS wavefront amplitude in nanometers. Small
            enough to stay in the linear regime (a few nanometers) yet bright
            enough for signal to noise.
        light: Amplitude on the pupil, shape ``(y, x)``, such as the data of the model
            field. The RMS weights each cell by its modulus, and a cell without light
            does not count. None counts every cell of the grid alike, for a caller who
            has no pupil.
        n_probes: Number of probes (each applied as a positive and a negative
            pair).
        seed: Base PRNG seed, so a probe set is deterministic.

    Returns:
        A list of ``n_probes`` command vectors (each shape ``(n_modes,)``).
        They are stacked-command probes as they stand for a model with this
        one mirror; for a model with several mirrors place each with
        ``DarkZoneModel.embed_command``.
    """
    require_float64("probe_set", basis, amplitude_nm)
    if not isinstance(basis, ModeBasis) or basis.n_modes == 0:
        raise ValueError(
            "probe_set needs a dense mode stack; this basis stores none "
            "(an ActuatorLattice) so pass lattice.influence_basis(grid) or build its "
            "probes from actuator commands"
        )
    modes = basis.B
    n_modes = basis.n_modes
    weight = jnp.ones(basis.grid_shape) if light is None else jnp.abs(light)
    probes = []
    for key in jax.random.split(jax.random.PRNGKey(seed), n_probes):
        coeffs = jax.random.normal(key, (n_modes,))
        opd = jnp.where(weight > 0, jnp.tensordot(coeffs, modes, axes=1), 0)
        rms = jnp.sqrt(jnp.average(opd**2, weights=weight))
        rms = eqx.error_if(
            rms,
            ~((rms > 0) & jnp.isfinite(rms)),
            "a probe needs positive illuminated RMS",
        )
        probes.append(coeffs * (amplitude_nm / rms))
    return probes


def pairwise_estimate(probe_fields, diff_images, *, regularization=0.0):
    """Batch pairwise-probe estimate of the complex focal field per pixel.

    Solves ``dI_j = 4 Re{conj(E) p_j}`` for ``E`` at every pixel. With
    ``x = [Re E; Im E]`` and observation matrix ``H = 4 [Re p_j, Im p_j]`` the
    per-pixel normal equations are ``x = (H^T H + reg I)^{-1} H^T z``. At least
    two probes with linearly independent ``(Re p, Im p)`` directions are needed
    for ``H`` to have rank two; a single probe recovers only one quadrature.

    Args:
        probe_fields: Complex model probe fields, shape ``(n_probes, n_pixels)``
            (the field each probe adds at the estimated pixels).
        diff_images: Measured probe-difference intensities ``I_+ - I_-``, shape
            ``(n_probes, n_pixels)``.
        regularization: Non-negative Tikhonov term stabilizing the per-pixel
            inverse (helps where the probe directions are near-degenerate).

    Returns:
        Complex field estimate, shape ``(n_pixels,)``.
    """
    require_float64("pairwise_estimate", probe_fields, diff_images, regularization)
    probe_fields = as_complex_leaf(probe_fields)
    diff_images = as_float_leaf(diff_images)
    # H per pixel: (n_pixels, n_probes, 2), stacking the real and imag rows.
    h_rows = 4.0 * jnp.stack([jnp.real(probe_fields), jnp.imag(probe_fields)], axis=-1)
    h = jnp.moveaxis(h_rows, 1, 0)  # (n_pixels, n_probes, 2)
    z = jnp.moveaxis(diff_images, 1, 0)[..., jnp.newaxis]  # (n_pixels, n_probes, 1)

    gram = jnp.einsum("kna,knb->kab", h, h)  # (n_pixels, 2, 2)
    rhs = jnp.einsum("kna,knb->kab", h, z)  # (n_pixels, 2, 1)
    penalty = as_float_leaf(regularization)
    penalty = eqx.error_if(
        penalty,
        ~(penalty >= 0) | ((penalty == 0) & jnp.any(jnp.linalg.matrix_rank(h) < 2)),
        "need independent probes or positive regularization",
    )
    reg = penalty * jnp.eye(2)
    x = jnp.linalg.solve(gram + reg, rhs)[..., 0]  # (n_pixels, 2)
    return x[:, 0] + 1j * x[:, 1]


class KalmanFieldEstimator(eqx.Module):
    """Recursive pairwise-probe field estimator (one probe pair per iteration).

    The batch estimator needs a full probe set every iteration because it keeps
    no memory. A Kalman filter carries the field estimate and its covariance
    forward through the control history, so the rank the batch needed all at
    once is instead accumulated over time and a single probe pair per iteration
    suffices (Groff 2016). The per-pixel state is ``[Re E; Im E]`` with a 2x2
    covariance; ``update`` runs a predict step (an optional known field change
    from the last deformable-mirror command, plus process noise) and a
    measurement update from one probe pair.

    Attributes:
        state: Per-pixel ``[Re E; Im E]``, shape ``(n_pixels, 2)``.
        covariance: Per-pixel error covariance, shape ``(n_pixels, 2, 2)``.
        process_noise: Scalar process-noise variance (drift between steps).
        measurement_noise: Scalar measurement-noise variance (detector).
    """

    state: jax.Array = eqx.field(converter=as_float_leaf)
    covariance: jax.Array = eqx.field(converter=as_float_leaf)
    process_noise: float = eqx.field(static=True)
    measurement_noise: float = eqx.field(static=True)

    @classmethod
    def init(cls, n_pixels, *, initial_variance, process_noise, measurement_noise):
        """A diffuse prior: zero field, ``initial_variance`` on each quadrature."""
        require_float64(
            "KalmanFieldEstimator.init",
            initial_variance,
            process_noise,
            measurement_noise,
        )
        return cls(
            state=jnp.zeros((n_pixels, 2)),
            covariance=jnp.tile(initial_variance * jnp.eye(2), (n_pixels, 1, 1)),
            process_noise=process_noise,
            measurement_noise=measurement_noise,
        )

    @property
    def field(self):
        """The current complex field estimate, shape ``(n_pixels,)``."""
        return self.state[:, 0] + 1j * self.state[:, 1]

    def update(self, probe_field, diff_image, *, field_change=None):
        """One predict-and-update step from a single probe pair.

        Args:
            probe_field: The probe's model field, shape ``(n_pixels,)`` complex.
            diff_image: The measured difference ``I_+ - I_-``, shape
                ``(n_pixels,)``.
            field_change: Known field change since the last step (the applied
                deformable-mirror delta propagated to the focal plane); defaults
                to none.

        Returns:
            A new ``KalmanFieldEstimator`` with the updated state and covariance.
        """
        require_float64(
            "KalmanFieldEstimator.update", self, probe_field, diff_image, field_change
        )
        probe_field = as_complex_leaf(probe_field)
        n_pixels = self.state.shape[0]
        if field_change is None:
            shift = jnp.zeros((n_pixels, 2))
        else:
            shift = jnp.stack([jnp.real(field_change), jnp.imag(field_change)], axis=-1)
        x_pred = self.state + shift
        p_pred = self.covariance + self.process_noise * jnp.eye(2)

        # Measurement: z = H x + noise, H = 4 [Re p, Im p] (one row per pixel).
        h = 4.0 * jnp.stack([jnp.real(probe_field), jnp.imag(probe_field)], axis=-1)
        h = h[:, jnp.newaxis, :]  # (n_pixels, 1, 2)
        z = diff_image[:, jnp.newaxis]  # (n_pixels, 1)

        ph_t = jnp.einsum("kij,klj->kil", p_pred, h)  # (n_pixels, 2, 1)
        s = jnp.einsum("kij,kjl->kil", h, ph_t) + self.measurement_noise  # (k,1,1)
        gain = ph_t / jnp.where(s > 0, s, 1.0)  # (n_pixels, 2, 1)
        innovation = z - jnp.einsum("kij,kj->ki", h, x_pred)  # (n_pixels, 1)
        innovation = eqx.error_if(
            innovation,
            jnp.any((s[..., 0] == 0) & (innovation != 0)),
            "inconsistent exact observation",
        )
        x_new = x_pred + gain[..., 0] * innovation  # (n_pixels, 2)
        kh = jnp.einsum("kil,klj->kij", gain, h)  # (n_pixels, 2, 2)
        p_new = jnp.einsum("kij,kjl->kil", jnp.eye(2) - kh, p_pred)
        return eqx.tree_at(lambda e: (e.state, e.covariance), self, (x_new, p_new))


def zwfs_reconstruct(image, reference, interaction, *, regularization=0.0):
    """Least-squares low-order coefficients from a Zernike-WFS image.

    Inverts the calibrated interaction matrix: solves
    ``(Z^T Z + reg I) c = Z^T (image - reference)`` for the mode coefficients.

    Args:
        image: The measured sensor image.
        reference: The image of the flat wavefront.
        interaction: The ``(n_pixels, n_modes)`` interaction matrix.
        regularization: Non-negative Tikhonov term for the inverse.

    Returns:
        Minimum-norm coefficients at zero penalty, shape ``(n_modes,)``.
    """
    require_float64("zwfs_reconstruct", image, reference, interaction, regularization)
    interaction = as_float_leaf(interaction)
    diff = (as_float_leaf(image) - as_float_leaf(reference)).reshape(-1)
    n_modes = interaction.shape[1]
    gram = interaction.T @ interaction + regularization * jnp.eye(n_modes)
    penalty = as_float_leaf(regularization)
    penalty = eqx.error_if(penalty, ~(penalty >= 0), "negative regularization")
    return jax.lax.cond(
        penalty == 0,
        lambda: jnp.linalg.pinv(interaction) @ diff,
        lambda: jnp.linalg.solve(gram, interaction.T @ diff),
    )
