"""Tests of the dark-zone model and the control laws over it."""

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
)
from scenes import dig

from tiptilt.control import (
    DarkZoneModel,
    EFCController,
    MatrixFreeEFCController,
    StrokeMinController,
    _command_layout,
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


def _dig(
    path,
    field,
    dm_indices,
    mask,
    *,
    n_steps,
    gain,
    regularization,
    matrix_free=False,
    cg_iterations=100,
    cg_tol=1e-6,
    pixel_weights=None,
):
    """Build the model and the law on the true field, then dig."""
    model = DarkZoneModel.build(
        path,
        dm_indices,
        mask,
        jacobian_field=field,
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
    return dig(model, controller, field, n_steps)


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


def test_embed_command_places_a_mirror_and_refuses_a_stranger():
    """Fails if a probe lands on the wrong mirror or a bad one is accepted."""
    path, field, mask = _relay_setup()
    model = DarkZoneModel.build(path, (0, 2), mask, jacobian_field=field)
    n_each = path.stages[0].op.basis.n_modes
    ones = jnp.ones(n_each)
    stacked = model.embed_command(ones, 2)
    np.testing.assert_array_equal(stacked, jnp.concatenate([0 * ones, ones]))
    with pytest.raises(ValueError, match="not one of"):
        model.embed_command(ones, 1)
    with pytest.raises(ValueError, match="coefficients"):
        model.embed_command(jnp.ones(n_each + 1), 0)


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


class TestDarkZoneDig:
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

    def test_the_law_digs_a_weighted_zone(self):
        """Fails if a law over a weighted model cannot dig its zone."""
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


def test_duplicate_mirror_alias():
    """A negative stage index can name the same mirror again."""
    path, _, _ = _setup()
    with pytest.raises(ValueError, match="once"):
        _command_layout(path, (0, -2))


def test_zero_weight_zone():
    """A mean contrast needs positive weight."""
    path, field, mask = _setup()
    with pytest.raises(ValueError, match="positive sum"):
        DarkZoneModel.build(
            path,
            0,
            mask,
            jacobian_field=field,
            pixel_weights=jnp.zeros(int(mask.sum())),
            materialize_jacobian=False,
        )


def test_feasible_field_needs_no_stroke():
    """Zero motion is optimal for a field already below the bound."""
    path, field, mask = _setup()
    model = DarkZoneModel.build(path, 0, mask, jacobian_field=field)
    law = StrokeMinController.build(model, target_contrast=1.0)
    estimate = jnp.full((int(mask.sum()),), 0.01 + 0.02j)
    np.testing.assert_array_equal(law.command_delta(estimate)[1], 0.0)


def test_one_iteration_residual():
    """The two real quadratures have distinct singular values."""
    path, field, mask = _setup()
    model = DarkZoneModel.build(
        path, 0, mask, jacobian_field=field, materialize_jacobian=False
    )
    law = MatrixFreeEFCController.build(
        model, gain=1.0, regularization=1e-6, max_iterations=1, tol=1e-13
    )
    with pytest.raises(Exception, match="CG residual"):
        law.command_delta(jnp.full((int(mask.sum()),), 0.01 + 0.02j))
