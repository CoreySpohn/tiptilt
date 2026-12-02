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
from hwoutils.leaves import as_complex_leaf, as_float_leaf, as_leaf
from hwoutils.precision import require_float64
from jaxtyping import Array
from physicaloptix import Field, ModeBasis, PlaneKind


def probe_set(basis, *, amplitude_nm, n_probes=3, seed=0):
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
    probes = []
    for key in jax.random.split(jax.random.PRNGKey(seed), n_probes):
        coeffs = jax.random.normal(key, (n_modes,))
        opd = jnp.tensordot(coeffs, modes, axes=1)
        rms = jnp.sqrt(jnp.mean(opd**2))
        probes.append(coeffs * (amplitude_nm / rms))
    return probes


def _mask_dark_zone(data, mask):
    """Flatten a focal array over the dark zone, chromatic-stack aware.

    ``(ny, nx) -> (n_dark,)`` and ``(nlam, ny, nx) -> (nlam, n_dark)``.
    """
    return data[mask] if data.ndim == 2 else data[:, mask]


def probe_measurement(plant, model, command, probe, *, key=None):
    """One probe's model field and measured difference image over a dark zone.

    Applies the probe as a positive and negative deformable-mirror pair around
    ``command``, measures the two focal images through ``plant.intensity`` (the
    only door to the truth, including its detector), and computes the
    symmetric model probe field ``(f(+) - f(-))/2`` from the model's design
    field and design path. The symmetric form cancels the even (quadratic)
    deformable-mirror nonlinearity, matching the symmetric difference image.

    Args:
        plant: The ``Plant`` measured.
        model: The ``DarkZoneModel`` whose design field and path give the probe
            model and whose mask selects the dark zone.
        command: The stacked command the probe is applied around.
        probe: A stacked-command probe vector of length ``model.n_total``.
        key: PRNG key for the detector, split into the two images; needed when
            the plant has a detector.

    Returns:
        ``(probe_field, diff_image)``: complex model field and real ``I_+ - I_-``,
        both flattened over the model's mask to ``(n_dark,)``, or ``(nlam,
        n_dark)`` for a chromatic field (one row per wavelength / sub-band).
    """
    require_float64("probe_measurement", plant, model, command, probe)
    probe = as_float_leaf(probe)
    if probe.shape != (model.n_total,):
        raise ValueError(
            f"a probe is a stacked command of length {model.n_total}, got shape "
            f"{probe.shape}; place a single mirror's probe with "
            "DarkZoneModel.embed_command"
        )
    if plant.detector is None:
        key_plus = key_minus = None
    elif key is None:
        raise ValueError(
            "this plant has a detector; pass key= (to the driver or to "
            "probe_measurement)"
        )
    else:
        key_plus, key_minus = jax.random.split(key)
    i_plus = plant.intensity(command + probe, key=key_plus)
    i_minus = plant.intensity(command - probe, key=key_minus)
    diff = _mask_dark_zone(i_plus - i_minus, model.mask)
    model_plus = model.focal(command + probe)
    model_minus = model.focal(command - probe)
    probe_field = 0.5 * _mask_dark_zone(model_plus - model_minus, model.mask)
    return probe_field, diff


def estimate_field_pairwise(
    plant, model, command, probes, *, key=None, regularization=0.0
):
    """Pairwise-probe estimate of the dark-zone field of a plant.

    Applies each probe as a positive and negative deformable-mirror pair,
    measures the two focal images through ``plant.intensity`` (so the plant's
    detector adds its noise), and computes each probe's added field from the
    model's design field and path (the unaberrated design, keeping the estimate
    honest, since a real system has only the model, not the true field). The
    per-pixel batch least squares then returns the complex dark-zone field.

    Args:
        plant: The ``Plant`` measured.
        model: The ``DarkZoneModel`` supplying the design probe model and the
            dark-zone mask.
        command: Current stacked command the probes are applied around.
        probes: Stacked-command probe vectors, each of length ``model.n_total``
            (see :func:`probe_set`).
        key: PRNG key for the detector (split per image); required if the plant
            has a detector.
        regularization: Tikhonov term for the per-pixel solve.

    Returns:
        Complex field estimate over the masked pixels, shape ``(n_dark,)``, or
        ``(nlam, n_dark)`` for a chromatic field -- one independent
        sub-band estimate per wavelength (the per-pixel solve treats each
        wavelength/pixel as its own unknown).
    """
    require_float64(
        "estimate_field_pairwise", plant, model, command, probes, regularization
    )
    command = as_float_leaf(command)
    keys = (
        list(jax.random.split(key, len(probes)))
        if plant.detector is not None
        else [None] * len(probes)
    )

    probe_fields, diff_images = [], []
    for probe, probe_key in zip(probes, keys, strict=True):
        probe_field, diff = probe_measurement(
            plant, model, command, probe, key=probe_key
        )
        probe_fields.append(probe_field)
        diff_images.append(diff)

    # Fold any wavelength axis into the per-pixel solve, then restore its shape:
    # (n_probes, n_dark) stays (n_dark,); (n_probes, nlam, n_dark) -> (nlam, n_dark).
    stacked_fields = jnp.stack(probe_fields)
    stacked_diffs = jnp.stack(diff_images)
    trailing = stacked_fields.shape[1:]
    estimate = pairwise_estimate(
        stacked_fields.reshape(stacked_fields.shape[0], -1),
        stacked_diffs.reshape(stacked_diffs.shape[0], -1),
        regularization=regularization,
    )
    return estimate.reshape(trailing)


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
    reg = regularization * jnp.eye(2)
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
        gain = ph_t / s  # (n_pixels, 2, 1)
        innovation = z - jnp.einsum("kij,kj->ki", h, x_pred)  # (n_pixels, 1)
        x_new = x_pred + gain[..., 0] * innovation  # (n_pixels, 2)
        kh = jnp.einsum("kil,klj->kij", gain, h)  # (n_pixels, 2, 2)
        p_new = jnp.einsum("kij,kjl->kil", jnp.eye(2) - kh, p_pred)
        return eqx.tree_at(lambda e: (e.state, e.covariance), self, (x_new, p_new))


def zwfs_calibrate(sensor, aperture_field, mode_basis, *, wavelength_nm):
    """Reference image and per-mode interaction matrix of a Zernike WFS.

    Linearizes the sensor image about the flat wavefront: pushes each mode of
    ``mode_basis`` through ``sensor`` (via ``jax.jacfwd``) and stacks the
    intensity response, so the low-order phase is recovered by inverting the
    interaction matrix. This is the standard low-order-WFS calibration.

    Args:
        sensor: A ``ZernikeWavefrontSensor``.
        aperture_field: The flat (unaberrated) pupil field.
        mode_basis: The low-order ``ModeBasis`` to sense (drop piston).
        wavelength_nm: Wavelength for the OPD-to-phase conversion.

    Returns:
        ``(reference_image, interaction)``: the flat-wavefront sensor image and
        the ``(n_pixels, n_modes)`` intensity response matrix.
    """
    require_float64("zwfs_calibrate", sensor, aperture_field, mode_basis, wavelength_nm)
    modes = mode_basis.B
    n_modes = modes.shape[0]
    aperture = aperture_field.data
    grid = aperture_field.grid
    spectrum = aperture_field.spectrum

    def image_of(coeffs):
        opd = jnp.tensordot(coeffs, modes, axes=1)
        field = Field(
            data=aperture * jnp.exp(1j * 2.0 * jnp.pi * opd / wavelength_nm),
            grid=grid,
            plane=PlaneKind.PUPIL,
            spectrum=spectrum,
        )
        return jnp.abs(sensor(field).data) ** 2

    reference = image_of(jnp.zeros(n_modes))
    jac = jax.jacfwd(image_of)(jnp.zeros(n_modes))  # (npix, npix, n_modes)
    return reference, jac.reshape(-1, n_modes)


def zwfs_reconstruct(image, reference, interaction, *, regularization=0.0):
    """Least-squares low-order coefficients from a Zernike-WFS image.

    Inverts the calibrated interaction matrix: solves
    ``(Z^T Z + reg I) c = Z^T (image - reference)`` for the mode coefficients.

    Args:
        image: The measured sensor image.
        reference: The flat-wavefront reference image from :func:`zwfs_calibrate`.
        interaction: The ``(n_pixels, n_modes)`` interaction matrix.
        regularization: Non-negative Tikhonov term for the inverse.

    Returns:
        The reconstructed mode coefficients, shape ``(n_modes,)``.
    """
    require_float64("zwfs_reconstruct", image, reference, interaction, regularization)
    interaction = as_float_leaf(interaction)
    diff = (as_float_leaf(image) - as_float_leaf(reference)).reshape(-1)
    n_modes = interaction.shape[1]
    gram = interaction.T @ interaction + regularization * jnp.eye(n_modes)
    return jnp.linalg.solve(gram, interaction.T @ diff)


class AbstractEstimator(eqx.Module):
    """The estimation seam: a dark-zone field estimate per control step.

    ``estimate(model, command, plant, key) -> (new_self, e_hat)`` where
    ``model`` is the loop's ``DarkZoneModel``, ``command`` the current stacked
    DM command, ``plant`` the true system and ``e_hat`` the UNWEIGHTED complex
    dark-zone estimate (``(n_dark,)`` mono, ``(nlam, n_dark)`` broadband).
    Stateless estimators return themselves unchanged; recursive ones (Kalman)
    advance their carried state. The estimated drivers unroll in Python, so
    estimators may hold plain-Python bookkeeping.

    An estimator holds no true value. An honest estimator measures through
    ``plant.intensity`` and models the probes with the model's design field;
    only the oracle asks the plant for its true field.
    """

    def estimate(self, model, command, plant, *, key=None):
        """One measurement of the dark-zone field at the given command."""
        raise NotImplementedError


class OracleEstimator(AbstractEstimator):
    """Perfect knowledge: read the true field from the plant.

    The achievable-contrast reference every honest estimator is compared
    against (a real system cannot take this shortcut). It holds nothing: the
    truth is the plant's.
    """

    def estimate(self, model, command, plant, *, key=None):
        """Ask the plant for its true field and read the dark zone."""
        require_float64("OracleEstimator.estimate", self, model, command, plant)
        return self, model.dark_zone_unweighted(plant.field(command))


class PairwiseEstimator(AbstractEstimator):
    """Batch pairwise probing: a full probe set every step. Stateless.

    Wraps :func:`estimate_field_pairwise` on the seam: each step applies the
    probe set as positive/negative pairs around the current command, measures
    the difference images through the plant (including its detector), and
    solves the per-pixel least squares against the model's DESIGN probe
    fields.

    Attributes:
        probes: Stacked-command probe vectors, each of length ``model.n_total``.
        regularization: Tikhonov term of the per-pixel solve.
    """

    probes: tuple
    regularization: float = eqx.field(static=True, default=0.0)

    def __check_init__(self):
        """Refuse a structurally invalid object at construction."""
        if len(self.probes) == 0:
            raise ValueError("PairwiseEstimator needs at least one probe")

    def estimate(self, model, command, plant, *, key=None):
        """A batch pairwise estimate at the current command."""
        require_float64("PairwiseEstimator.estimate", self, model, command, plant)
        e_hat = estimate_field_pairwise(
            plant,
            model,
            command,
            list(self.probes),
            key=key,
            regularization=self.regularization,
        )
        return self, e_hat


class KalmanEstimator(AbstractEstimator):
    """Recursive estimation: one probe pair per step, rank over time.

    Wraps :class:`KalmanFieldEstimator` on the seam. Each step predicts the
    field change from the applied command delta through the model Jacobian
    (unweighted), measures ONE probe pair, and updates the per-pixel filter.
    The carried state is the filter plus the last command and the probe
    cycle position.

    Attributes:
        filter: The per-pixel Kalman filter.
        probes: Stacked-command probe vectors, cycled one per step.
        step_index: Position in the probe cycle.
        last_command: The command the previous estimate was made at.
    """

    filter: KalmanFieldEstimator
    probes: tuple
    step_index: Array = eqx.field(converter=as_leaf)
    last_command: Array

    @classmethod
    def build(
        cls,
        model,
        *,
        probes,
        initial_variance=1.0,
        process_noise=1e-12,
        measurement_noise=1e-16,
    ):
        """A fresh filter sized to the model's stacked dark zone.

        The default hyperparameters suit a near-noiseless model: trust the
        measurements (small R) but keep a little process noise so the filter
        stays responsive to residual model error as the hole digs.

        Args:
            model: The loop's ``DarkZoneModel``.
            probes: Stacked-command probe vectors, each of length
                ``model.n_total`` (cycled).
            initial_variance: Diffuse prior variance per quadrature.
            process_noise: Per-step process-noise variance.
            measurement_noise: Detector-noise variance.

        Returns:
            A ``KalmanEstimator``.

        Raises:
            ValueError: If the model has no materialized Jacobian, the probe
                tuple is empty, or a probe is not of length ``model.n_total``.
        """
        require_float64(
            "KalmanEstimator.build",
            model,
            probes,
            initial_variance,
            process_noise,
            measurement_noise,
        )
        if not model.has_jacobian:
            raise ValueError(
                "KalmanEstimator needs a materialized Jacobian; build the "
                "DarkZoneModel with materialize_jacobian=True"
            )
        probes = tuple(probes)
        if len(probes) == 0:
            raise ValueError("KalmanEstimator needs at least one probe")
        for probe in probes:
            shape = jnp.shape(probe)
            if shape != (model.n_total,):
                raise ValueError(
                    f"a probe is a stacked command of length {model.n_total}, "
                    f"got shape {shape}; place a single mirror's probe with "
                    "DarkZoneModel.embed_command"
                )
        return cls(
            filter=KalmanFieldEstimator.init(
                model.stack_weights.shape[0],
                initial_variance=initial_variance,
                process_noise=process_noise,
                measurement_noise=measurement_noise,
            ),
            probes=probes,
            step_index=0,
            last_command=jnp.zeros(model.n_total),
        )

    def estimate(self, model, command, plant, *, key=None):
        """Predict through the command delta, update from one probe pair."""
        require_float64("KalmanEstimator.estimate", self, model, command, plant)
        # The filter state is the UNWEIGHTED per-(wavelength, pixel) field, so
        # predict with the unweighted field change; the sqrt-weighting enters
        # only in the controller's residual.
        g_unweighted = model.g_dz / model.stack_weights[:, jnp.newaxis]
        field_change = g_unweighted @ (command - self.last_command)
        probe = self.probes[int(self.step_index) % len(self.probes)]
        probe_field, diff = probe_measurement(plant, model, command, probe, key=key)
        new_filter = self.filter.update(
            probe_field.reshape(-1), diff.reshape(-1), field_change=field_change
        )
        new_self = eqx.tree_at(
            lambda e: (e.filter, e.step_index, e.last_command),
            self,
            (new_filter, self.step_index + 1, command),
        )
        return new_self, new_filter.field
