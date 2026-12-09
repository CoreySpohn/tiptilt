"""Dark-hole maintenance: hold a dug hole against wavefront drift.

Digging and maintaining are different regimes of the same seams. Digging
starts cold with a large static error; maintenance starts from a DUG command
(``command0``) with a small time-varying drift injected upstream, senses it
interleaved with science, and corrects it every frame. The driver here
threads the same ``AbstractEstimator`` / ``AbstractController`` seams as
``close_dark_hole``, with two maintenance-specific pieces:

- the drift is a law of the ``Plant`` (the TRUE system): each step the plant is
  advanced to the frame time with ``Plant.at``, which sets the drift
  ``PhaseScreen`` of the true path. The model (Jacobian, probe model) is passed
  unchanged and never sees the drift -- honesty is preserved by construction.
  The law is a ``TabulatedSpeckleField`` (read at scene days through its
  ``elapsed_s``) or any ``callable(time_d) -> coefficients``;
- the control Jacobian is linearized AT ``command0`` (the mirror is a true
  exponential, so the Jacobian rotates with the base point), the operating
  point a dig-from-cold loop does not have.

``make_detector`` wraps a shared detector readout into the
mean-preserving normalized-intensity form the estimators consume, so a
brighter star adds signal-to-noise, never loop gain.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.constants import s2d
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import require_float64
from optixstuff import FocalResponse, FramePlan, Rates, SelectedInstrument
from optixstuff.spectral import Quadrature

from tiptilt._loop import _closed_loop
from tiptilt.control import _check_loop_objects
from tiptilt.plant import _coefficients_of
from tiptilt.speckle import TabulatedSpeckleField


def make_detector(
    *,
    detector_model,
    wavelength_nm,
    flux,
    exposure_time=1.0,
    reference_peak=1.0,
):
    """A mean-preserving detector wrapper for normalized-intensity images.

    Scales an image (in units of ``reference_peak``) to photoelectrons,
    draws with the supplied detector, and scales the counts back,
    so the expectation of the output equals the input image: more flux means
    LESS noise, never more loop gain. The known dark/CIC mean is subtracted.
    Photon budgets stay a separate metric
    axis.

    With a selected instrument the image electrons pass through its
    ``detector_frame``, so installed pixel records and the pixel response
    reach the drawn frame. The normalization stays the detector yield of one
    pixel: a charge-conserving response blurs the image, as the sensor would.

    Args:
        flux: Photons/s per unit normalized intensity (the star brightness).
        exposure_time: Exposure seconds per frame in the single sensor band.
        detector_model: Detector or GaussianDetector with readout noise, or a
            selected instrument holding one.
        wavelength_nm: Sensor wavelength at which detector yield is evaluated.
        reference_peak: The intensity that corresponds to unit normalized
            image (e.g. the telescope PSF peak).

    Returns:
        ``callable(image, key) -> image`` in the same normalized units.

    Raises:
        ValueError: If a bare detector has a pixel response installed, which
            raw electrons would skip.
    """
    selected = (
        detector_model if isinstance(detector_model, SelectedInstrument) else None
    )
    if selected is not None:
        detector_model = selected.detector
    elif detector_model.pixel_response is not None:
        raise ValueError(
            "raw electron rates skip the installed pixel response: pass the "
            "SelectedInstrument so the frame goes through detector_frame"
        )
    quadrature = Quadrature.monochromatic(wavelength_nm)
    plan = FramePlan(exposure_time, 1)
    # The yield of one pixel sets the normalization; it is not a detector image.
    unit_rates = detector_model.electrons(
        Rates(quadrature, "photon", star_leakage=jnp.full((1, 1), flux))
    )
    unit_total = unit_rates.total()
    scale = (unit_total * plan.live_time_s)[0]
    background, _ = detector_model.mean_and_variance(
        Rates(quadrature.bands, "electron"), plan
    )

    @eqx.filter_jit
    def detector(image, key):
        photons = Rates(
            quadrature,
            "photon",
            star_leakage=jnp.maximum(image / reference_peak, 0.0)[None, None] * flux,
        )
        rates = detector_model.electrons(photons)
        if selected is not None:
            rates = selected.detector_frame(rates)
        counts = detector_model.draw(key, rates, plan)[0] - background[0]
        return reference_peak * counts / scale

    return detector


def maintain_dark_hole(
    plant,
    model,
    controller,
    estimator,
    *,
    n_steps,
    dt_s,
    command0=None,
    key=None,
    start_time_d=0.0,
    return_trajectory=False,
):
    """Hold a dark hole against injected wavefront drift.

    Each step: advance the plant's drift to the frame time (``Plant.at``),
    measure (via the estimator, through the plant's detector when it has one),
    and correct with the controller built ONCE at the operating point. The
    plant, the model, the controller and the estimator are built by the caller
    exactly as for :func:`tiptilt.control.close_dark_hole`: the plant owns the
    true path, entrance field, detector and drift law; the model owns the
    design path, the mirrors, the dark-zone mask and the pixel weights.
    Linearize the model at the held command (``DarkZoneModel.build(...,
    operating_point=command0)``, the honest maintenance operating point). The
    model is passed unmodified, so its Jacobian and its probe model never see
    the drift and the loop is honest by construction. A zero-gain controller
    is the open-loop reference.

    Args:
        plant: The ``Plant`` of the loop, built with ``drift`` and
            ``drift_stage`` (a plant without a drift law holds a static
            system).
        model: The ``DarkZoneModel`` of the loop (the design).
        controller: An ``AbstractController`` built on that model, for example
            ``EFCController.build(model, gain=..., regularization=...)`` or a
            ``PredictiveController``.
        estimator: An ``AbstractEstimator``, for example ``OracleEstimator()``,
            ``PairwiseEstimator`` or ``KalmanEstimator.build(model, ...)``.
        n_steps: Number of maintenance frames.
        dt_s: Seconds per frame (the drift clock).
        command0: The pre-dug DM command to hold; defaults to the model's
            operating point (zeros unless the model was linearized elsewhere).
        key: PRNG key for the detector, split per frame.
        start_time_d: Scene days at the first frame.
        return_trajectory: Also return the per-frame command trajectory
            (the command HELD during each frame, aligned with the history).

    Returns:
        ``(command, contrast_history)``: the final stacked command and the
        TRUE (drifted) dark-zone contrast at each frame. With
        ``return_trajectory=True``, ``(command, contrast_history,
        trajectory)`` where ``trajectory`` has shape ``(n_steps, n_total)``
        and ``trajectory[0]`` is ``command0``.

    Raises:
        TypeError: If ``plant``, ``model``, ``controller`` or ``estimator`` is
            not a ``Plant``, ``DarkZoneModel``, ``AbstractController`` or
            ``AbstractEstimator``.
        ValueError: If the plant and the model do not split the command alike
            or do not share a focal grid.
    """
    require_float64("maintain_dark_hole", plant, model, controller, estimator, command0)
    _check_loop_objects(plant, model, controller, estimator)
    command0 = model.operating_point if command0 is None else as_float_leaf(command0)
    keys = None if key is None else jax.random.split(key, n_steps)

    def step(state, i):
        command, sensor, law = state
        plant_t = plant.at(start_time_d + i * dt_s * s2d)
        contrast = model.contrast(plant_t.field(command))
        sensor, e_hat = sensor.estimate(
            model, command, plant_t, key=None if keys is None else keys[i]
        )
        law, delta = law.command_delta(e_hat)
        # the command HELD during this frame, aligned with its contrast
        return (command + delta, sensor, law), (contrast, command)

    (command, _, _), (history, trajectory) = _closed_loop(
        step, (command0, estimator, controller), n_steps, True
    )
    if return_trajectory:
        return command, history, trajectory
    return command, history


def maintained_residual_field(
    plant,
    model,
    controller,
    estimator,
    *,
    n_steps,
    dt_s,
    epoch=None,
    epoch_d=None,
    **maintain_kwargs,
):
    """The maintenance loop's residual, delivered through the speckle seam.

    Runs :func:`maintain_dark_hole` and packages what the CONTROLLER leaves
    behind as a ``TabulatedSpeckleField``: the nominal field is the dug
    operating point, the sensitivity stacks the drift screen's modes with
    the deformable mirrors' modes, and the tabulated trajectory is the true
    per-frame state ``[drift(t_k), command(t_k) - command0]``. Because the
    result implements the ``optixstuff.AbstractSpeckleField`` contract, the
    imaging and yield layers consume the controller-conditioned residual --
    the honest speckle floor -- with no change on their side. The coherent
    pinning term is on by default: residual speckles near a dug hole
    interfere with the static floor, which is the statistics that matter
    there.

    Export about a SETTLED operating point: dig, then run this same
    maintenance loop drift-free until it sits at its own regularized fixed
    point, and pass that command as ``command0``. A merely-dug operating
    point leaves a large drift-independent transient in the trajectory (the
    controller jumping from the dig's fixed point to its own, since the loop
    re-linearizes about ``command0``), and that excursion is exactly what
    the linearized export cannot represent.

    Args:
        plant: The ``Plant`` of the loop, built with ``drift`` and
            ``drift_stage``: its true path carries the drift screen and the
            mirrors, and the export is taken on that path and its true
            entrance field.
        model: The ``DarkZoneModel`` of the loop, linearized at the settled
            ``command0``.
        controller: An ``AbstractController`` built on that model (a
            zero-gain one is the open-loop reference field).
        estimator: An ``AbstractEstimator``, for example ``OracleEstimator()``.
        n_steps: Number of maintenance frames.
        dt_s: Seconds per frame.
        epoch: Day zero of the field's clock, an ``Epoch``, the scene epoch that
            ``epoch_d`` was measured from. A drift field defaults to its own epoch,
            and an explicit epoch must match it. A plain callable drift needs an
            explicit epoch and receives days from it. In the float32 lane, use the
            event epoch.
        epoch_d: Days from ``epoch`` mapping to ``time_s = 0``. When both
            ``epoch`` and ``epoch_d`` are omitted, a drift field supplies its own
            ``epoch_d``; otherwise the default is 0.0. The renderer passes days on
            ``epoch`` obtained from the event with ``Exposure.on_epoch``.
        **maintain_kwargs: Forwarded to :func:`maintain_dark_hole`
            (``command0``, ``key``).

    Returns:
        ``(field, contrast_history)``: the ``TabulatedSpeckleField`` and the
        maintenance loop's true dark-zone contrast per frame. The field's
        response has no remainder record (its sensitivity is an unbounded
        tangent), so its realizations report ``NO_LINEAR_BOUND``; the
        contrast history is from exact propagation and needs no word.

    Raises:
        ValueError: If the plant has no drift law. If the drift field has no
            epoch or its epoch differs from the explicit epoch. If a plain
            callable drift has no explicit epoch.
    """
    require_float64("maintained_residual_field", plant, model, controller, estimator)
    _check_loop_objects(plant, model, controller, estimator)
    drift = plant.drift
    if drift is None:
        raise ValueError(
            "maintained_residual_field needs a plant built with a drift law"
        )
    eps_of = _coefficients_of(drift)
    if eps_of is not drift:
        drift_epoch = getattr(drift, "epoch", None)
        if drift_epoch is None:
            raise ValueError(f"drift field {type(drift).__name__} must carry an epoch")
        if epoch is None:
            epoch = drift_epoch
            if epoch_d is None:
                epoch_d = drift.epoch_d
        elif epoch != drift_epoch:
            raise ValueError(
                f"the drift field reads days on its own epoch {drift_epoch!r}, which "
                f"differs from the requested epoch {epoch!r}. "
                "Omit epoch (it defaults to plant.drift.epoch) and re-express "
                "epoch_d on that epoch."
            )
    elif epoch is None:
        raise ValueError("a plain callable drift needs an explicit epoch")
    if epoch_d is None:
        epoch_d = 0.0
    _command, history, trajectory = maintain_dark_hole(
        plant,
        model,
        controller,
        estimator,
        n_steps=n_steps,
        dt_s=dt_s,
        return_trajectory=True,
        start_time_d=epoch_d,
        **maintain_kwargs,
    )
    input_field = plant.input_field
    command0 = trajectory[0]
    optic = plant.path.stages[plant.drift_stage].op
    n_drift = optic.command.size
    zero_drift = jnp.zeros(n_drift)

    def full_focal(drift_coeffs, command):
        return plant.with_drift(drift_coeffs).field(command)

    e_nom = full_focal(zero_drift, command0)
    g_drift = jax.jacfwd(full_focal, argnums=0)(zero_drift, command0)
    g_command = jax.jacfwd(full_focal, argnums=1)(zero_drift, command0)
    sensitivity = jnp.concatenate(
        [jnp.moveaxis(g_drift, -1, 0), jnp.moveaxis(g_command, -1, 0)], axis=0
    )
    times_s = dt_s * jnp.arange(n_steps)
    scene_days = epoch_d + times_s * s2d
    if eps_of is not drift:  # a drift field is wrapped, and traces
        drift_table = jax.vmap(eps_of)(scene_days)
    else:  # a plain callable need not trace
        drift_table = jnp.stack([jnp.asarray(eps_of(float(day))) for day in scene_days])
    eps_table = jnp.concatenate([drift_table, trajectory - command0], axis=1)
    # The entrance field is in hand, so the photometric reference is derived
    # here rather than asked of the caller: realized maps are per-pixel flux
    # fractions of the pre-coronagraph input energy.
    output, _ = plant.path.propagate(input_field)
    # No record: the sensitivity is a jacfwd tangent with no remainder bound.
    response = FocalResponse(
        e_nom,
        sensitivity,
        output.grid,
        input_field.energy(),
        output.grid.frame.reference_wavelength_nm,
        wavelength_law="opd",
        remainder=None,
    )
    field = TabulatedSpeckleField(
        response, times_s, eps_table, epoch=epoch, epoch_d=epoch_d
    )
    return field, history
