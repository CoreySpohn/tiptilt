"""Tests for the single-DM electric-field-conjugation dark-hole loop."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import nm2m
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band, Quadrature
from physicaloptix import (
    Field,
    Fraunhofer,
    Fresnel,
    ModeBasis,
    OpticalPath,
    PhaseScreen,
    PlaneKind,
    Stage,
    broadcast_to_spectrum,
    fourier_dm_basis,
)

from tiptilt import Plant
from tiptilt.control import (
    DarkZoneModel,
    EFCController,
    MatrixFreeEFCController,
    PredictiveController,
    StrokeMinController,
    close_dark_hole,
)
from tiptilt.sensing import (
    AbstractEstimator,
    KalmanEstimator,
    OracleEstimator,
    PairwiseEstimator,
    probe_set,
)

pytestmark = pytest.mark.float64_only(reason="wavefront control")

WL = 500.0
_KS = [(3, 1), (3, 0), (3, 2), (2, 1), (4, 1), (3, -1)]
# A richer symmetric set around the (3, 0) speckle for the two-DM demonstration.
_RELAY_KS = [(3, 0), (3, 1), (3, -1), (2, 0), (4, 0), (2, 1), (4, 1), (3, 2), (3, -2)]
DIAM_M = 0.02


def _fourier_dm(npix, amp_nm=5.0, freqs=None):
    x_grid, y_grid = map(np.asarray, PixelGrid.pupil(npix).coordinates())
    modes = []
    for kx, ky in freqs or _KS:
        arg = 2 * np.pi * (kx * x_grid + ky * y_grid)
        modes.append(amp_nm * np.cos(arg))
        modes.append(amp_nm * np.sin(arg))
    stack = jnp.asarray(np.stack(modes))
    return ModeBasis(B=stack, coeffs=jnp.zeros(stack.shape[0]))


class _TwinOracle(AbstractEstimator):
    """The oracle read under another type, so the driver takes its generic path."""

    def estimate(self, model, command, plant, *, key=None):
        return self, model.dark_zone_unweighted(plant.field(command))


def _dig(
    path,
    field,
    dm_indices,
    mask,
    *,
    n_steps,
    gain,
    regularization,
    estimator="oracle",
    model_field=None,
    probes=None,
    probe_dm=None,
    matrix_free=False,
    cg_iterations=100,
    cg_tol=1e-6,
    pixel_weights=None,
):
    """Build the controller and estimator on one model, then run the loop.

    The honest estimated loops linearize on ``model_field`` (the unaberrated
    design, the model's ``design_field``); the oracle linearizes on the true
    field.
    """
    estimated = estimator != "oracle"
    design = model_field if estimated and model_field is not None else field
    model = DarkZoneModel.build(
        path,
        dm_indices,
        mask,
        jacobian_field=design,
        pixel_weights=pixel_weights,
        materialize_jacobian=not matrix_free,
    )
    if matrix_free:
        controller = MatrixFreeEFCController.build(
            model,
            gain=gain,
            regularization=regularization,
            max_iterations=cg_iterations,
            tol=cg_tol,
        )
    else:
        controller = EFCController.build(
            model, gain=gain, regularization=regularization
        )
    plant = Plant.build(path, field, dm_indices)
    if estimator == "oracle":
        sensor = OracleEstimator()
    else:
        probe_dm = model.indices[0] if probe_dm is None else probe_dm
        stacked = tuple(model.embed_command(probe, probe_dm) for probe in probes)
        if estimator == "pairwise":
            sensor = PairwiseEstimator(stacked, regularization=regularization)
        else:
            sensor = KalmanEstimator.build(model, probes=stacked)
    return close_dark_hole(plant, model, controller, sensor, n_steps=n_steps)


def _setup(npix=16):
    pupil = PixelGrid.pupil(npix)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, DIAM_M, "circumscribed"))
    x_grid, y_grid = map(np.asarray, pupil.coordinates())
    aperture = (x_grid**2 + y_grid**2 <= 0.25).astype(float)
    aberration = 3.0 * np.cos(2 * np.pi * (3 * x_grid + 1 * y_grid))  # nm, freq (3,1)
    e_in = aperture * np.exp(1j * 2 * np.pi * aberration / WL)
    field = Field(data=jnp.asarray(e_in), grid=pupil, plane=PlaneKind.PUPIL)
    path = OpticalPath(
        stages=(
            Stage("dm", PhaseScreen(_fourier_dm(npix), pupil, wavelength_nm=WL)),
            Stage("science", Fraunhofer(grid_in=pupil, grid_out=focal)),
        )
    )
    fx_grid, fy_grid = map(np.asarray, focal.coordinates())
    # A small one-sided dark zone around the aberration's speckle at (3, 1) lambda/D.
    mask = (np.abs(fx_grid - 3.0) < 0.4) & (np.abs(fy_grid - 1.0) < 0.4)
    return path, field, jnp.asarray(mask)


def _relay_setup(npix=16, alpha=0.0556):
    """A two-DM relay with an AMPLITUDE aberration: a real focal speckle a pupil
    phase DM cannot null (wrong quadrature), but two DMs can via Talbot amplitude.

    ``alpha`` is set near the Talbot peak for the (3, 0) speckle (pi alpha 3^2
    approximately pi/2), so the out-of-pupil DM has strong amplitude authority.
    """
    pupil = PixelGrid.pupil(npix)
    focal = PixelGrid.focal(32, 0.5, Frame(WL, DIAM_M, "circumscribed"))
    x_grid, y_grid = map(np.asarray, pupil.coordinates())
    aperture = (x_grid**2 + y_grid**2 <= 0.25).astype(float)
    amplitude_ripple = 1.0 + 0.15 * np.cos(2 * np.pi * 3 * x_grid)  # (3, 0) speckle
    e_in = (aperture * amplitude_ripple).astype(complex)
    field = Field(data=jnp.asarray(e_in), grid=pupil, plane=PlaneKind.PUPIL)
    z = alpha * DIAM_M**2 / (WL * nm2m)

    def fresnel(distance_m, plane_in, plane_out):
        return Fresnel(
            grid=pupil,
            distance_m=distance_m,
            beam_diameter_m=DIAM_M,
            wavelength_nm=WL,
            plane_in=plane_in,
            plane_out=plane_out,
            on_undersampled="record",
        )

    dm_basis = _fourier_dm(npix, freqs=_RELAY_KS)
    path = OpticalPath(
        stages=(
            Stage("dm1", PhaseScreen(dm_basis, pupil, wavelength_nm=WL)),
            Stage("relay", fresnel(z, PlaneKind.PUPIL, PlaneKind.INTERMEDIATE)),
            Stage(
                "dm2",
                PhaseScreen(
                    dm_basis, pupil, wavelength_nm=WL, plane=PlaneKind.INTERMEDIATE
                ),
            ),
            Stage("relay_back", fresnel(-z, PlaneKind.INTERMEDIATE, PlaneKind.PUPIL)),
            Stage("science", Fraunhofer(grid_in=pupil, grid_out=focal)),
        )
    )
    fx_grid, fy_grid = map(np.asarray, focal.coordinates())
    # A TWO-SIDED zone: a pupil phase DM cannot null a real symmetric speckle at
    # both +3 and -3 at once (its modes are imaginary-symmetric or real-anti-
    # symmetric); the out-of-pupil DM supplies the missing real-symmetric quadrature.
    both_sides = (np.abs(fx_grid - 3.0) < 0.6) | (np.abs(fx_grid + 3.0) < 0.6)
    mask = both_sides & (np.abs(fy_grid) < 0.6)
    return path, field, jnp.asarray(mask)


def _relay_estimated_setup(npix=16, alpha=0.0556):
    """The two-DM relay of ``_relay_setup`` plus the unaberrated model field and
    the DM basis, for the honest (probe-estimated) two-DM loop. The model omits
    the amplitude ripple, so the probe response is modelled without the unknown
    aberration exactly as real hardware must."""
    path, field, mask = _relay_setup(npix=npix, alpha=alpha)
    pupil = PixelGrid.pupil(npix)
    x_grid, y_grid = map(np.asarray, pupil.coordinates())
    aperture = (x_grid**2 + y_grid**2 <= 0.25).astype(complex)
    model_field = Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)
    dm_basis = _fourier_dm(npix, freqs=_RELAY_KS)
    return path, dm_basis, field, model_field, mask


class TestTwoDeformableMirrors:
    def test_command_spans_both_mirrors(self):
        path, field, mask = _relay_setup()
        command, _ = _dig(
            path, field, (0, 2), mask, n_steps=2, gain=0.3, regularization=1e-4
        )
        n_each = path.stages[0].op.basis.n_modes
        assert command.shape == (2 * n_each,)

    @pytest.mark.slow
    def test_two_dm_nulls_amplitude_that_one_dm_cannot(self):
        """A single pupil phase DM cannot null the two-sided real-symmetric
        amplitude speckle (its modes are imaginary-symmetric or real-anti-
        symmetric), so it floors near the initial contrast; the out-of-pupil
        second DM supplies the missing real-symmetric quadrature, so two DMs dig
        far deeper."""
        path, field, mask = _relay_setup()
        _, hist_two = _dig(
            path, field, (0, 2), mask, n_steps=30, gain=0.5, regularization=1e-7
        )
        _, hist_one = _dig(
            path, field, (0,), mask, n_steps=30, gain=0.5, regularization=1e-7
        )
        assert hist_one[-1] > 0.3 * hist_one[0]  # one DM cannot null it
        assert hist_two[-1] < 1e-6 * hist_two[0]  # two DMs reach a deep null
        assert hist_two[-1] < 1e-3 * hist_one[-1]  # decisively deeper

    def test_is_differentiable_in_gain(self):
        path, field, mask = _relay_setup()

        def final_contrast(gain):
            _, history = _dig(
                path, field, (0, 2), mask, n_steps=6, gain=gain, regularization=1e-6
            )
            return history[-1]

        grad = jax.grad(final_contrast)(0.5)
        assert jnp.isfinite(grad)

    @pytest.mark.slow
    def test_two_dm_digs_a_broadband_dark_hole(self):
        """A chromatic input field digs a broadband hole: the dark-zone response
        is stacked over wavelengths. A single DM (chromatic phase only) floors on
        the band-averaged amplitude speckle; two DMs reduce it, though the
        chromatic broadband null floors above the monochromatic case (the
        contrast-vs-bandwidth tradeoff, not a DOF or sensing limit)."""
        path, mono, mask = _relay_setup()
        field = broadcast_to_spectrum(
            mono, Quadrature.build((Band(WL * 0.925, WL * 1.075),), order=3)
        )
        _, hist_two = _dig(
            path, field, (0, 2), mask, n_steps=30, gain=0.5, regularization=1e-7
        )
        _, hist_one = _dig(
            path, field, (0,), mask, n_steps=30, gain=0.5, regularization=1e-7
        )
        assert hist_one[-1] > 0.8 * hist_one[0]  # one DM cannot null it broadband
        assert hist_two[-1] < 0.6 * hist_two[0]  # two DMs reduce the band contrast
        assert hist_two[-1] < 0.6 * hist_one[-1]  # the broadband two-DM advantage


class TestMatrixFreeEFC:
    def test_delta_matches_the_dense_law(self):
        """CG on jvp/vjp products solves the SAME regularized normal equations
        as the dense control matrix, so the two deltas agree to CG tolerance."""
        path, field, mask = _relay_setup()
        dense_model = DarkZoneModel.build(path, (0, 2), mask, jacobian_field=field)
        free_model = DarkZoneModel.build(
            path, (0, 2), mask, jacobian_field=field, materialize_jacobian=False
        )
        assert dense_model.has_jacobian and not free_model.has_jacobian
        estimate = dense_model.dark_zone_unweighted(
            dense_model.focal_of(jnp.zeros(dense_model.n_total), field)
        )
        _, dense_delta = EFCController.build(
            dense_model, gain=1.0, regularization=1e-4
        ).command_delta(estimate)
        _, free_delta = MatrixFreeEFCController.build(
            free_model,
            gain=1.0,
            regularization=1e-4,
            max_iterations=500,
            tol=1e-10,
        ).command_delta(estimate)
        assert jnp.linalg.norm(free_delta - dense_delta) < 1e-6 * jnp.linalg.norm(
            dense_delta
        )

    def test_dense_laws_refuse_an_unmaterialized_model(self):
        path, field, mask = _relay_setup()
        free_model = DarkZoneModel.build(
            path, (0, 2), mask, jacobian_field=field, materialize_jacobian=False
        )
        with pytest.raises(ValueError, match="materialized Jacobian"):
            EFCController.build(free_model, gain=1.0, regularization=1e-4)
        with pytest.raises(ValueError, match="materialized Jacobian"):
            StrokeMinController.build(free_model, target_contrast=1e-8)

    @pytest.mark.slow
    def test_matrix_free_loop_digs_like_the_dense_loop(self):
        path, field, mask = _relay_setup()
        _, hist_dense = _dig(
            path, field, (0, 2), mask, n_steps=12, gain=0.5, regularization=1e-7
        )
        _, hist_free = _dig(
            path,
            field,
            (0, 2),
            mask,
            n_steps=12,
            gain=0.5,
            regularization=1e-7,
            matrix_free=True,
            cg_iterations=300,
            cg_tol=1e-9,
        )
        assert hist_free[-1] < 1e-4 * hist_free[0]
        assert hist_free[-1] < 3.0 * hist_dense[-1]

    def test_kalman_refuses_an_unmaterialized_model(self):
        path, field, mask = _relay_setup()
        free_model = DarkZoneModel.build(
            path, (0, 2), mask, jacobian_field=field, materialize_jacobian=False
        )
        with pytest.raises(ValueError, match="materialized Jacobian"):
            KalmanEstimator.build(free_model, probes=[jnp.zeros(free_model.n_total)])

    def test_matrix_free_oracle_gain_pullback(self):
        """Fails if a traced gain leaves top-level JIT options on the pullback."""
        path, field, mask = _setup()
        model = DarkZoneModel.build(
            path, 0, mask, jacobian_field=field, materialize_jacobian=False
        )
        plant = Plant.build(path, field, 0)

        def final_contrast(gain, estimator):
            controller = MatrixFreeEFCController.build(
                model, gain=gain, regularization=1e-4, max_iterations=5
            )
            _, history = close_dark_hole(plant, model, controller, estimator, n_steps=2)
            return history[-1]

        _, pullback = jax.vjp(lambda gain: final_contrast(gain, OracleEstimator()), 0.5)
        (actual,) = jax.jit(pullback)(1.0)
        expected = jax.grad(final_contrast)(0.5, _TwinOracle())
        np.testing.assert_allclose(actual, expected, rtol=1e-6)  # CG tolerance

    def test_matrix_free_oracle_loop_matches_its_unrolled_twin(self, monkeypatch):
        """Fails if the wrong JIT owns the option or a command update is lost."""
        path, field, mask = _relay_setup()
        model = DarkZoneModel.build(
            path, (0, 2), mask, jacobian_field=field, materialize_jacobian=False
        )
        controller = MatrixFreeEFCController.build(model, gain=0.5, regularization=1e-7)
        plant = Plant.build(path, field, (0, 2))

        def dig():
            return close_dark_hole(
                plant, model, controller, OracleEstimator(), n_steps=3
            )

        step_options = []
        filter_jit = eqx.filter_jit

        def record_options(fn, **kwargs):
            if fn.__name__ == "relinearize_and_correct":
                step_options.append(kwargs.get("compiler_options"))
            return filter_jit(fn, **kwargs)

        monkeypatch.setattr(eqx, "filter_jit", record_options)
        options = {"xla_disable_hlo_passes": "constant_folding"}
        standalone = dig()
        nested = jax.jit(dig, compiler_options=options)()
        assert step_options == [options, None]

        expected_command, expected_history = close_dark_hole(
            plant, model, controller, _TwinOracle(), n_steps=3
        )
        for command, history in (standalone, nested):
            np.testing.assert_allclose(history, expected_history, rtol=controller.tol)
            error = jnp.linalg.norm(command - expected_command)
            assert error <= controller.tol * jnp.linalg.norm(expected_command)


class TestCloseDarkHole:
    @pytest.mark.slow
    def test_reduces_dark_zone_intensity(self):
        """Best case: the aberration lies in the DM span and the null is
        underdetermined (fewer masked pixels than modes), so the loop reaches a
        deep null. A real dark hole floors at the out-of-DM-span residual."""
        path, field, mask = _setup()
        _, history = _dig(
            path, field, 0, mask, n_steps=20, gain=0.5, regularization=1e-6
        )
        assert history[-1] < 1e-3 * history[0]

    def test_rejects_empty_dark_zone(self):
        path, field, _ = _setup()
        empty = jnp.zeros((32, 32), dtype=bool)
        with pytest.raises(ValueError, match="dark_zone"):
            _dig(path, field, 0, empty, n_steps=3, gain=0.5, regularization=1e-6)

    def test_rejects_non_deformable_mirror_stage(self):
        path, field, mask = _setup()
        with pytest.raises(TypeError, match="PhaseScreen"):
            # stage 1 is the Fraunhofer, not a deformable mirror.
            _dig(path, field, 1, mask, n_steps=3, gain=0.5, regularization=1e-6)

    def test_rejects_nonpositive_regularization(self):
        path, field, mask = _setup()
        with pytest.raises(ValueError, match="regularization"):
            _dig(path, field, 0, mask, n_steps=3, gain=0.5, regularization=0.0)

    def test_is_differentiable_in_gain(self):
        path, field, mask = _setup()

        def final_contrast(gain):
            _, history = _dig(
                path, field, 0, mask, n_steps=8, gain=gain, regularization=1e-6
            )
            return history[-1]

        grad = jax.grad(final_contrast)(0.5)
        assert jnp.isfinite(grad)

    def test_oracle_scan_carries_a_stateful_controller(self):
        """The oracle scan advances the controller it carries.

        A ``PredictiveController`` keeps the last estimate as state; the seams
        driven by hand carry it, and the scan must give the same history. The
        same law with ``alpha=0`` is the plain EFC history, which the carried
        state must move away from.
        """
        path, field, mask = _setup()
        model = DarkZoneModel.build(path, 0, mask, jacobian_field=field)

        def law(alpha):
            return PredictiveController.build(
                model, gain=0.5, regularization=1e-6, alpha=alpha
            )

        def by_hand(controller):
            command, history = jnp.zeros(model.n_total), []
            for _ in range(6):
                data = model.focal_of(command, field)
                history.append(model.contrast(data))
                controller, delta = controller.command_delta(
                    model.dark_zone_unweighted(data)
                )
                command = command + delta
            return command, jnp.stack(history)

        sensor = OracleEstimator()
        plant = Plant.build(path, field, 0)
        command, scan = close_dark_hole(plant, model, law(1.0), sensor, n_steps=6)
        hand_command, hand = by_hand(law(1.0))
        np.testing.assert_allclose(np.asarray(scan), np.asarray(hand), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(command), np.asarray(hand_command))
        _, plain = close_dark_hole(plant, model, law(0.0), sensor, n_steps=6)
        assert float(jnp.max(jnp.abs(scan[2:] / plain[2:] - 1.0))) > 0.1

    def test_oracle_scan_matches_the_generic_loop_for_every_controller(self):
        """The scan and the unrolled loop are one loop: a twin sensor of another
        type takes the generic path and must give the same history."""
        path, field, mask = _setup()
        model = DarkZoneModel.build(path, 0, mask, jacobian_field=field)
        controllers = (
            EFCController.build(model, gain=0.5, regularization=1e-6),
            PredictiveController.build(model, gain=0.5, regularization=1e-6),
            StrokeMinController.build(model, target_contrast=1e-8),
        )
        plant = Plant.build(path, field, 0)
        for controller in controllers:
            _, scan = close_dark_hole(
                plant, model, controller, OracleEstimator(), n_steps=5
            )
            _, generic = close_dark_hole(
                plant, model, controller, _TwinOracle(), n_steps=5
            )
            np.testing.assert_allclose(
                np.asarray(scan), np.asarray(generic), rtol=1e-9
            )  # tol: algorithm, one scan and one unrolled reduction order

    def test_the_loop_scores_the_plants_field(self):
        """The truth is the plant's ``input_field``: a plant on the unaberrated
        field reports that field's contrast, not the model's."""
        path, field, mask = _setup()
        model = DarkZoneModel.build(path, 0, mask, jacobian_field=field)
        controller = EFCController.build(model, gain=0.5, regularization=1e-6)
        clean = eqx.tree_at(
            lambda f: f.data, field, jnp.abs(field.data).astype(field.data.dtype)
        )
        zero = jnp.zeros(model.n_total)
        want = float(model.contrast(model.focal_of(zero, clean)))
        other = float(model.contrast(model.focal_of(zero, field)))
        _, history = close_dark_hole(
            Plant.build(path, clean, 0), model, controller, OracleEstimator(), n_steps=1
        )
        assert want != pytest.approx(other, rel=0.1)
        np.testing.assert_allclose(float(history[0]), want, rtol=1e-12)


def _estimated_setup(npix=32, nfoc=64, pscale=0.25):
    """A pupil -> Fourier-DM -> focal path with a phase aberration and a
    one-sided (single-DM-nullable) dark zone, plus its unaberrated model."""
    pupil = PixelGrid.pupil(npix)
    focal = PixelGrid.focal(nfoc, pscale, Frame(WL, DIAM_M, "circumscribed"))
    xg, yg = map(np.asarray, pupil.coordinates())
    aperture = (xg**2 + yg**2 <= 0.25).astype(complex)
    dm = fourier_dm_basis(pupil, n_actuators=16, k_min=2.0, k_max=7.0)
    path = OpticalPath(
        stages=(
            Stage("dm", PhaseScreen(dm, pupil, wavelength_nm=WL)),
            Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),
        )
    )
    opd = 4.0 * np.cos(2 * np.pi * 4 * xg) + 3.0 * np.cos(2 * np.pi * 5 * xg + 0.7)
    input_field = Field(
        data=jnp.asarray(aperture * np.exp(1j * 2 * np.pi * opd / WL)),
        grid=pupil,
        plane=PlaneKind.PUPIL,
    )
    model_field = Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)
    fxg, fyg = map(np.asarray, focal.coordinates())
    r = np.hypot(fxg, fyg)
    mask = jnp.asarray((r >= 2.0) & (r <= 7.0) & (fxg > 1.0))  # one-sided D-shape
    return path, dm, input_field, model_field, mask


class TestEstimatedLoop:
    @pytest.mark.slow
    def test_pairwise_loop_digs_with_an_honest_model(self):
        path, dm, input_field, model_field, mask = _estimated_setup()
        probes = probe_set(dm, amplitude_nm=2.0, light=model_field.data, n_probes=4)
        _, history = _dig(
            path,
            input_field,
            0,
            mask,
            n_steps=20,
            gain=0.4,
            regularization=1e-6,
            estimator="pairwise",
            model_field=model_field,
            probes=probes,
        )
        # Digs about an order of magnitude; depth floors on the model mismatch
        # (the probe response is modelled without the unknown aberration).
        assert float(history[-1]) < 0.2 * float(history[0])

    @pytest.mark.slow
    def test_kalman_loop_digs_with_one_probe_per_step(self):
        path, dm, input_field, model_field, mask = _estimated_setup()
        probes = probe_set(dm, amplitude_nm=2.0, light=model_field.data, n_probes=2)
        _, history = _dig(
            path,
            input_field,
            0,
            mask,
            n_steps=30,
            gain=0.4,
            regularization=1e-6,
            estimator="kalman",
            model_field=model_field,
            probes=probes,
        )
        assert float(history[-1]) < 0.2 * float(history[0])

    @pytest.mark.slow
    def test_oracle_still_digs_deeper_than_estimated(self):
        path, dm, input_field, model_field, mask = _estimated_setup()
        probes = probe_set(dm, amplitude_nm=2.0, light=model_field.data, n_probes=4)
        _, oracle = _dig(
            path,
            input_field,
            0,
            mask,
            n_steps=20,
            gain=0.4,
            regularization=1e-6,
        )
        _, est = _dig(
            path,
            input_field,
            0,
            mask,
            n_steps=20,
            gain=0.4,
            regularization=1e-6,
            estimator="pairwise",
            model_field=model_field,
            probes=probes,
        )
        assert float(oracle[-1]) < float(est[-1])  # perfect knowledge digs deeper

    @pytest.mark.parametrize("estimator", ["oracle", "pairwise", None])
    def test_rejects_an_estimator_that_is_not_a_seam_object(self, estimator):
        path, _dm, input_field, _model_field, mask = _estimated_setup()
        model = DarkZoneModel.build(path, 0, mask, jacobian_field=input_field)
        with pytest.raises(TypeError, match="AbstractEstimator"):
            close_dark_hole(
                Plant.build(path, input_field, 0),
                model,
                EFCController.build(model, gain=0.4, regularization=1e-6),
                estimator,
                n_steps=3,
            )

    def test_rejects_a_controller_that_is_not_a_seam_object(self):
        path, _dm, input_field, _model_field, mask = _estimated_setup()
        model = DarkZoneModel.build(path, 0, mask, jacobian_field=input_field)
        with pytest.raises(TypeError, match="AbstractController"):
            close_dark_hole(
                Plant.build(path, input_field, 0),
                model,
                "efc",
                OracleEstimator(),
                n_steps=3,
            )

    def test_rejects_a_model_that_is_not_a_dark_zone_model(self):
        path, _dm, input_field, _model_field, mask = _estimated_setup()
        model = DarkZoneModel.build(path, 0, mask, jacobian_field=input_field)
        with pytest.raises(TypeError, match="DarkZoneModel"):
            close_dark_hole(
                Plant.build(path, input_field, 0),
                path,
                EFCController.build(model, gain=0.4, regularization=1e-6),
                OracleEstimator(),
                n_steps=3,
            )


class TestEstimatedTwoDeformableMirrors:
    """The honest loop across two DMs: probe one mirror, estimate the dark-zone
    field, drive both mirrors. No oracle read of the true field."""

    @pytest.mark.slow
    def test_estimated_two_dm_beats_estimated_one_dm(self):
        """A single pupil phase DM cannot null the two-sided real-symmetric
        amplitude speckle whether it reads the true field or estimates it. Two
        DMs supply the out-of-pupil Talbot amplitude quadrature, and the honest
        probe-estimated loop reaches it WITHOUT the oracle: estimated two-DM
        control digs the two-sided hole decisively below the estimated single-DM
        floor."""
        path, dm_basis, field, model_field, mask = _relay_estimated_setup()
        probes = probe_set(
            dm_basis, amplitude_nm=2.0, light=model_field.data, n_probes=4
        )
        _, hist_two = _dig(
            path,
            field,
            (0, 2),
            mask,
            n_steps=30,
            gain=0.5,
            regularization=1e-6,
            estimator="pairwise",
            model_field=model_field,
            probes=probes,
            probe_dm=0,
        )
        _, hist_one = _dig(
            path,
            field,
            (0,),
            mask,
            n_steps=30,
            gain=0.5,
            regularization=1e-6,
            estimator="pairwise",
            model_field=model_field,
            probes=probes,
            probe_dm=0,
        )
        assert hist_one[-1] > 0.3 * hist_one[0]  # one DM cannot null it
        assert hist_two[-1] < 0.1 * hist_two[0]  # two DMs dig the two-sided hole
        assert hist_two[-1] < 0.1 * hist_one[-1]  # decisively deeper, honestly

    @pytest.mark.slow
    def test_estimated_two_dm_digs_a_broadband_hole(self):
        """The honest loop digs a BROADBAND two-sided hole: sub-band pairwise
        probing estimates the field per wavelength, and two DMs null the stacked
        per-wavelength response. A single chromatic phase DM floors on the band-
        averaged amplitude speckle; two DMs reduce the band contrast to a broadband
        floor set by the CHROMATIC tax (monochromatically the same mirrors dig far
        deeper; the oracle hits the same floor), all from probe images."""
        path, dm_basis, mono, model_mono, mask = _relay_estimated_setup()
        spectrum = Quadrature.build((Band(WL * 0.925, WL * 1.075),), order=3)
        field = broadcast_to_spectrum(mono, spectrum)
        model = broadcast_to_spectrum(model_mono, spectrum)
        probes = probe_set(
            dm_basis, amplitude_nm=2.0, light=model_mono.data, n_probes=4
        )
        _, hist_two = _dig(
            path,
            field,
            (0, 2),
            mask,
            n_steps=30,
            gain=0.5,
            regularization=1e-6,
            estimator="pairwise",
            model_field=model,
            probes=probes,
            probe_dm=0,
        )
        _, hist_one = _dig(
            path,
            field,
            (0,),
            mask,
            n_steps=30,
            gain=0.5,
            regularization=1e-6,
            estimator="pairwise",
            model_field=model,
            probes=probes,
            probe_dm=0,
        )
        assert hist_one[-1] > 0.5 * hist_one[0]  # one DM cannot null it broadband
        assert hist_two[-1] < 0.6 * hist_two[0]  # two DMs reduce the band contrast
        assert hist_two[-1] < 0.6 * hist_one[-1]  # the honest broadband two-DM edge

    @pytest.mark.slow
    def test_estimated_two_dm_kalman_broadband(self):
        """The recursive Kalman estimator also drives a broadband two-DM hole:
        one probe pair per step, per sub-band (the per-(wavelength, pixel) state
        accumulates rank over time), digging the band contrast from probe images."""
        path, dm_basis, mono, model_mono, mask = _relay_estimated_setup()
        spectrum = Quadrature.build((Band(WL * 0.925, WL * 1.075),), order=3)
        field = broadcast_to_spectrum(mono, spectrum)
        model = broadcast_to_spectrum(model_mono, spectrum)
        probes = probe_set(
            dm_basis, amplitude_nm=2.0, light=model_mono.data, n_probes=3
        )
        _, history = _dig(
            path,
            field,
            (0, 2),
            mask,
            n_steps=35,
            gain=0.4,
            regularization=1e-6,
            estimator="kalman",
            model_field=model,
            probes=probes,
            probe_dm=0,
        )
        assert float(history[-1]) < 0.6 * float(history[0])  # digs the broadband hole


def _weighted_setup(npix=16, nfoc=32, pscale=0.5):
    """A path with a WIDE dark zone, so a spatial weighting has room to act.

    The default ``_setup`` zone is a couple of pixels around one speckle,
    which cannot distinguish "dig here" from "dig there".
    """
    pupil = PixelGrid.pupil(npix)
    focal = PixelGrid.focal(nfoc, pscale, Frame(WL, DIAM_M, "circumscribed"))
    x_grid, y_grid = map(np.asarray, pupil.coordinates())
    aperture = (x_grid**2 + y_grid**2 <= 0.25).astype(float)
    aberration = sum(
        3.0 * np.cos(2 * np.pi * (kx * x_grid + ky * y_grid)) for kx, ky in _KS
    )
    e_in = aperture * np.exp(1j * 2 * np.pi * aberration / WL)
    field = Field(data=jnp.asarray(e_in), grid=pupil, plane=PlaneKind.PUPIL)
    path = OpticalPath(
        stages=(
            Stage("dm", PhaseScreen(_fourier_dm(npix), pupil, wavelength_nm=WL)),
            Stage("science", Fraunhofer(grid_in=pupil, grid_out=focal)),
        )
    )
    fx_grid, fy_grid = map(np.asarray, focal.coordinates())
    radius = np.hypot(fx_grid, fy_grid)
    mask = (radius > 1.5) & (radius < 5.0) & (fx_grid > 0.0)
    return path, field, jnp.asarray(mask), (fx_grid, fy_grid)


def _dz_coords(mask, grids):
    """The (x, y) focal coordinates of the dark-zone pixels, in mask order."""
    fx_grid, fy_grid = grids
    sel = np.asarray(mask)
    return fx_grid[sel], fy_grid[sel]


class TestPixelWeights:
    """Per-pixel weighted dark-zone objectives (gates W0-W3).

    The dark-zone metric already weights WAVELENGTHS; these open the same
    door on the spatial axis so a controller can be told where the contrast
    actually matters (a posterior-shaped confirmation hole) instead of only
    being handed a binary mask.
    """

    def test_w0_uniform_weights_are_the_unweighted_model(self):
        """W0: None and ones are the same model, bit for bit -- the feature
        cannot perturb any existing caller."""
        path, field, mask, _ = _weighted_setup()
        n_dz = int(jnp.sum(mask))
        base = DarkZoneModel.build(path, 0, mask, jacobian_field=field)
        ones = DarkZoneModel.build(
            path, 0, mask, jacobian_field=field, pixel_weights=jnp.ones(n_dz)
        )
        np.testing.assert_array_equal(np.asarray(base.g_dz), np.asarray(ones.g_dz))
        np.testing.assert_array_equal(
            np.asarray(base.stack_weights), np.asarray(ones.stack_weights)
        )
        data = base.focal_of(jnp.zeros(base.n_total), field)
        assert float(base.contrast(data)) == float(ones.contrast(data))

    def test_w1_delta_weights_equal_restricting_the_mask(self):
        """W1: a 0/1 weight is the hard-mask special case. Zero-weighted rows
        contribute nothing to the normal equations, so the command must match
        the one from a model built on the restricted mask alone."""
        path, field, mask, grids = _weighted_setup()
        fx_dz, _ = _dz_coords(mask, grids)
        inner = fx_dz < 3.0  # a sub-region of the zone

        sub_mask = np.zeros(np.asarray(mask).shape, dtype=bool)
        sel = np.asarray(mask)
        sub_mask[sel] = inner

        weighted = DarkZoneModel.build(
            path,
            0,
            mask,
            jacobian_field=field,
            pixel_weights=jnp.asarray(inner.astype(float)),
        )
        restricted = DarkZoneModel.build(
            path, 0, jnp.asarray(sub_mask), jacobian_field=field
        )
        kw = dict(gain=0.5, regularization=1e-6)
        _, delta_w = EFCController.build(weighted, **kw).command_delta(
            weighted.dark_zone_unweighted(
                weighted.focal_of(jnp.zeros(weighted.n_total), field)
            )
        )
        _, delta_r = EFCController.build(restricted, **kw).command_delta(
            restricted.dark_zone_unweighted(
                restricted.focal_of(jnp.zeros(restricted.n_total), field)
            )
        )
        np.testing.assert_allclose(
            np.asarray(delta_w), np.asarray(delta_r), rtol=1e-6, atol=1e-9
        )

    def test_w2_soft_weights_beat_a_matched_area_hard_mask(self):
        """W2: the motivating property. Against a broad Gaussian preference,
        a soft weighting digs a better WEIGHTED contrast than the best hard
        mask of comparable area -- which is the reason soft weights exist
        rather than just a smaller mask."""
        path, field, mask, grids = _weighted_setup()
        fx_dz, fy_dz = _dz_coords(mask, grids)
        # A broad preference centered in the zone (posterior-like, sigma ~ 1 l/D).
        soft = np.exp(-((fx_dz - 3.0) ** 2 + fy_dz**2) / (2.0 * 1.0**2))
        # The matched hard mask: the same total weight, but binary.
        cut = np.quantile(soft, 1.0 - soft.sum() / soft.size)
        hard = (soft >= cut).astype(float)

        def dug_weighted_contrast(weights):
            model = DarkZoneModel.build(
                path,
                0,
                mask,
                jacobian_field=field,
                pixel_weights=jnp.asarray(weights),
            )
            controller = EFCController.build(model, gain=0.5, regularization=1e-6)
            command = jnp.zeros(model.n_total)
            for _ in range(15):
                data = model.focal_of(command, field)
                _, delta = controller.command_delta(model.dark_zone_unweighted(data))
                command = command + delta
            # Score BOTH on the same soft objective.
            scorer = DarkZoneModel.build(
                path, 0, mask, jacobian_field=field, pixel_weights=jnp.asarray(soft)
            )
            return float(scorer.contrast(scorer.focal_of(command, field)))

        assert dug_weighted_contrast(soft) < dug_weighted_contrast(hard)

    def test_w3_spectral_and_pixel_weights_compose(self):
        """W3: the two axes multiply into stack_weights as
        sqrt(spectrum * pixel), and mono + uniform recovers W0's stacking.

        Fails if scoring a single wavelength slice applies spectral weights.
        """
        path, field, mask, _ = _weighted_setup()
        n_dz = int(jnp.sum(mask))
        rng = np.random.default_rng(0)
        pixel = jnp.asarray(rng.uniform(0.1, 2.0, n_dz))
        band = broadcast_to_spectrum(
            field, Quadrature.build((Band(WL * 0.95, WL * 1.05),), order=3)
        )

        model = DarkZoneModel.build(
            path, 0, mask, jacobian_field=band, pixel_weights=pixel
        )
        expected = np.sqrt(
            np.asarray(model.weights)[:, None] * np.asarray(pixel)[None, :]
        ).reshape(-1)
        np.testing.assert_allclose(
            np.asarray(model.stack_weights), expected, rtol=1e-12
        )
        mono = DarkZoneModel.build(path, 0, mask, jacobian_field=field)
        np.testing.assert_allclose(
            np.asarray(mono.stack_weights), np.ones(n_dz), rtol=1e-12
        )

        stack = model.focal_of(model.operating_point, band)
        for focal_slice in stack:
            intensity = np.abs(np.asarray(focal_slice)[mask]) ** 2
            expected_contrast = np.average(intensity, weights=pixel)
            np.testing.assert_allclose(
                model.contrast(focal_slice), expected_contrast, rtol=1e-12
            )

    def test_rejects_wrong_shaped_weights(self):
        path, field, mask, _ = _weighted_setup()
        with pytest.raises(ValueError, match="pixel_weights has shape"):
            DarkZoneModel.build(
                path, 0, mask, jacobian_field=field, pixel_weights=jnp.ones(3)
            )

    def test_rejects_negative_weights(self):
        path, field, mask, _ = _weighted_setup()
        n_dz = int(jnp.sum(mask))
        bad = jnp.asarray(np.r_[-1.0, np.ones(n_dz - 1)])
        with pytest.raises(ValueError, match="nonnegative"):
            DarkZoneModel.build(path, 0, mask, jacobian_field=field, pixel_weights=bad)

    def test_close_dark_hole_accepts_pixel_weights(self):
        """The driver threads the weights through to the model it builds."""
        path, field, mask, grids = _weighted_setup()
        fx_dz, fy_dz = _dz_coords(mask, grids)
        soft = jnp.asarray(np.exp(-((fx_dz - 3.0) ** 2 + fy_dz**2) / 2.0))
        _, history = _dig(
            path,
            field,
            0,
            mask,
            n_steps=12,
            gain=0.5,
            regularization=1e-6,
            pixel_weights=soft,
        )
        assert float(history[-1]) < float(history[0])
