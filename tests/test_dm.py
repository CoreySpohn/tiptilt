"""Tests for the programmable actuator-grid deformable mirror."""

import os
import subprocess
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import two_pi
from hwoutils.numerics import roundoff
from optixstuff.grids import Frame, PixelGrid
from physicaloptix import (
    BeamSplitter,
    Branch,
    Field,
    Fraunhofer,
    OpticalPath,
    OpticalSystem,
    PhaseScreen,
    PlaneKind,
    Stage,
    command_response,
    linearize_shared,
)

from tiptilt import Plant
from tiptilt.control import (
    DarkZoneModel,
    EFCController,
    close_dark_hole,
)
from tiptilt.dm import (
    ActuatorDM,
    ActuatorLattice,
)
from tiptilt.sensing import OracleEstimator

WL = 500.0


class TestActuatorLattice:
    def test_matches_the_explicit_gaussian_sum(self):
        """The surface IS the sum of Gaussian influence functions, with no
        periodic images: compare against the explicit per-actuator sum for a
        lattice that fills the grid and overhangs it (centers up to 0.05
        beyond the edge). Two length-n contractions cost at most four real
        roundings per term; allow twice that on the unsigned surface norm.
        """
        grid = PixelGrid.pupil(64)
        n, pitch, coupling = 12, 1.0 / 12, 0.15
        lattice = ActuatorLattice.build(
            grid, n_across=n, pitch=pitch, coupling=coupling, center=(0.01, -0.02)
        )
        command = jnp.asarray(np.random.default_rng(0).normal(size=n * n))
        surface = np.asarray(lattice.surface(command))
        xg, yg = map(np.asarray, grid.coordinates())
        centers = np.asarray(lattice.centers)
        assert np.abs(centers).max() > 0.5 - 0.5 * pitch
        terms = []
        for weight, (cx, cy) in zip(np.asarray(command), centers, strict=True):
            r2 = (xg.astype(np.float64) - cx) ** 2 + (yg.astype(np.float64) - cy) ** 2
            terms.append(weight * np.exp(np.log(coupling) * r2 / pitch**2))
        explicit = np.sum(terms, axis=0)
        scale = np.linalg.norm(np.sum(np.abs(terms), axis=0))
        n_ops = 8 * (n + 2)
        assert np.linalg.norm(surface - explicit) <= roundoff(
            scale, n_ops=n_ops, dtype=surface.dtype
        )
        assert lattice.n_modes == n * n

    def test_edge_poke_does_not_wrap_to_the_opposite_edge(self):
        """Fails on a periodic (FFT) evaluation. Poke the leftmost-column,
        middle-row actuator of a lattice that fills the grid: the sampled
        Gaussian is below 1e-30 at the right edge, while a periodic image
        lands half a pitch beyond the right edge and reads about 0.6 of the
        poke there.
        """
        grid = PixelGrid.pupil(64)
        n = 12
        pitch = 1.0 / n
        lattice = ActuatorLattice.build(grid, n_across=n, pitch=pitch)
        k = (n // 2) * n  # row n//2, column 0
        surface = np.asarray(lattice.surface(jnp.zeros(n * n).at[k].set(1.0)))
        xg, yg = map(np.asarray, grid.coordinates())
        cx, cy = np.asarray(lattice.centers)[k]
        sampled = np.exp(
            np.log(lattice.coupling) * ((xg - cx) ** 2 + (yg - cy) ** 2) / pitch**2
        )
        assert cx < -0.4 and abs(cy) < pitch
        right = surface[:, -4:]
        assert np.abs(right).max() <= roundoff(1.0, n_ops=16, dtype=surface.dtype)
        np.testing.assert_allclose(
            right,
            sampled[:, -4:],
            atol=float(roundoff(1.0, n_ops=16, dtype=surface.dtype)),
        )

    def test_overhanging_actuator_contributes_only_its_in_grid_tail(self):
        """A lattice wider than the grid: an actuator centered a full pitch
        beyond the left edge reaches in as its Gaussian tail and nothing
        appears at the right edge."""
        grid = PixelGrid.pupil(32)
        lattice = ActuatorLattice.build(grid, n_across=4, pitch=0.4, center=(0.0, 0.0))
        centers = np.asarray(lattice.centers)
        bottom = np.flatnonzero(centers[:, 1] == centers[:, 1].min())
        k = int(bottom[np.argmin(centers[bottom, 0])])
        assert centers[k, 0] < -0.5
        surface = np.asarray(lattice.surface(jnp.zeros(16).at[k].set(1.0)))
        xg, yg = map(np.asarray, grid.coordinates())
        sampled = np.exp(
            np.log(lattice.coupling)
            * ((xg - centers[k, 0]) ** 2 + (yg - centers[k, 1]) ** 2)
            / 0.4**2
        )
        np.testing.assert_allclose(
            surface, sampled, atol=float(roundoff(1.0, n_ops=16, dtype=surface.dtype))
        )
        assert np.abs(surface[:, -1]).max() < 1e-3

    def test_axis_order_is_row_major_y_x(self):
        """Poking the (row 0, column n-1) actuator moves the surface peak to
        the most negative y and most positive x."""
        grid = PixelGrid.pupil(64)
        n = 4
        lattice = ActuatorLattice.build(grid, n_across=n, pitch=0.1)
        command = jnp.zeros(n * n).at[n - 1].set(1.0)
        surface = np.asarray(lattice.surface(command))
        iy, ix = np.unravel_index(np.argmax(surface), surface.shape)
        coords = np.asarray(grid.coordinates().x[0])
        assert coords[ix] > 0.1 and coords[iy] < -0.1
        # A 1 nm poke; in this geometry the peak sample sits ~0.1 px off the
        # actuator center (a half-pixel miss would read 0.977).
        assert surface.max() == pytest.approx(1.0, rel=2e-3)

    @pytest.mark.float64_only(reason="wavefront control")
    def test_actuator_dm_is_a_phase_screen_that_the_driver_commands(self):
        """Fails if the driver or shared trunk cannot command an implicit lattice."""
        npix = 32
        grid = PixelGrid.pupil(npix)
        focal = PixelGrid.focal(48, 0.4, Frame(WL, 1.0, "circumscribed"))
        n = 12
        dm = ActuatorDM.build(grid, n_across=n, pitch=1.0 / n, wavelength_nm=WL)
        assert isinstance(dm, PhaseScreen)
        xg, yg = map(np.asarray, grid.coordinates())
        aperture = (xg**2 + yg**2 <= 0.25).astype(float)
        opd = 3.0 * np.cos(2 * np.pi * (3 * xg + yg))
        field = Field(
            data=jnp.asarray(aperture * np.exp(1j * 2 * np.pi * opd / WL)),
            grid=grid,
            plane=PlaneKind.PUPIL,
        )
        path = OpticalPath(
            stages=(
                Stage("dm", dm),
                Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),
            )
        )
        fxg, fyg = map(np.asarray, focal.coordinates())
        mask = jnp.asarray((np.abs(fxg - 3.0) < 0.8) & (np.abs(fyg - 1.0) < 0.8))
        model = DarkZoneModel.build(path, 0, mask, jacobian_field=field)
        command, history = close_dark_hole(
            Plant.build(path, field, 0),
            model,
            EFCController.build(model, gain=0.6, regularization=1e-6),
            OracleEstimator(),
            n_steps=12,
        )
        assert command.shape == (n * n,)
        assert float(history[-1]) < 0.1 * float(history[0])
        assert np.asarray(dm.surface(command)).shape == (npix, npix)
        split = BeamSplitter.energy(0.0, grid=grid, plane=PlaneKind.PUPIL)
        system = OpticalSystem(
            OpticalPath((Stage("dm", dm),)),
            split,
            (Branch("pupil", "transmit", OpticalPath(())),),
        )
        tangent = jnp.zeros_like(command).at[n + 1].set(1.0)
        got = command_response(system, field, "dm").jvp(tangent)["pupil"]
        expected = 1j * two_pi * dm.surface(tangent) * field.data / WL
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)

    def test_rejects_a_mismatched_grid_and_bad_parameters(self):
        lattice = ActuatorLattice.build(PixelGrid.pupil(16), n_across=4, pitch=0.2)
        with pytest.raises(ValueError, match="does not match grid"):
            ActuatorDM(lattice, PixelGrid.pupil(32), wavelength_nm=WL)
        with pytest.raises(ValueError, match="coupling"):
            ActuatorLattice.build(
                PixelGrid.pupil(16), n_across=4, pitch=0.2, coupling=1.5
            )
        with pytest.raises(ValueError, match="pitch"):
            ActuatorLattice.build(PixelGrid.pupil(16), n_across=4, pitch=0.0)


@pytest.mark.float64_only(reason="wavefront control")
class TestHardwareScenarios:
    def test_quantization_floor_ordering(self):
        from tiptilt.testbed import hardware_dm, run

        continuous = run(hardware_dm(), "oracle-efc").metrics.final_contrast
        fine = run(hardware_dm(dac_step_nm=0.5), "oracle-efc").metrics.final_contrast
        coarse = run(hardware_dm(dac_step_nm=3.0), "oracle-efc").metrics.final_contrast
        assert continuous < fine < coarse

    def test_stuck_actuator_still_digs(self):
        from tiptilt.testbed import hardware_dm, run

        result = run(hardware_dm(stuck_nm=40.0), "oracle-efc")
        open_loop = run(hardware_dm(stuck_nm=40.0), "open-loop")
        assert result.metrics.final_contrast < 0.3 * result.metrics.initial_contrast
        assert result.metrics.final_contrast < 0.3 * open_loop.metrics.final_contrast


def _actuator_setup(npix=24, n_across=8, **hardware):
    grid = PixelGrid.pupil(npix)
    device = ActuatorDM.build(
        grid, n_across=n_across, pitch=1.0 / n_across, wavelength_nm=WL, **hardware
    )
    xg, yg = map(np.asarray, grid.coordinates())
    aperture = (xg**2 + yg**2 <= 0.25).astype(complex)
    field = Field(data=jnp.asarray(aperture), grid=grid, plane=PlaneKind.PUPIL)
    return grid, device, field


def _ideal_screen(device, command):
    """The same lattice as a plain ideal mirror carrying ``command``."""
    return ActuatorDM(device.basis, device.grid, wavelength_nm=WL).with_command(
        jnp.asarray(command)
    )


class TestActuatorDMHardware:
    def test_ideal_device_applies_the_command_unchanged(self):
        _grid, device, field = _actuator_setup()
        n = device.command.size
        command = jnp.linspace(-3.0, 3.0, n)
        assert device.dac_step_nm is None and device.actuator_gains is None
        assert device.actuator_offsets_nm is None and device.stroke_limit_nm is None
        np.testing.assert_array_equal(
            np.asarray(device.with_command(command).opd()),
            np.asarray(device.basis.surface(command)),
        )
        np.testing.assert_array_equal(
            np.asarray(device.surface(command)),
            np.asarray(device.basis.surface(command)),
        )
        assert jnp.array_equal(device.realized_command(command), command)
        assert field.data.shape == device.grid.shape

    def test_quantization_staircase(self):
        _grid, device, field = _actuator_setup(dac_step_nm=2.0)
        n = device.command.size
        flat = device.with_command(jnp.zeros(n))
        sub_lsb = device.with_command(jnp.full(n, 0.9))  # below step/2 -> rounds to 0
        assert jnp.allclose(sub_lsb(field).data, flat(field).data)
        one_step = device.with_command(jnp.full(n, 1.4))  # rounds to 2.0
        ideal_two = _ideal_screen(device, jnp.full(n, 2.0))
        assert jnp.allclose(one_step(field).data, ideal_two(field).data)
        assert not jnp.allclose(one_step(field).data, flat(field).data)

    @pytest.mark.float64_only(reason="wavefront-control command Jacobian")
    def test_jacobian_keeps_gains_and_straight_through_quantizer(self):
        """Fails if command derivatives skip hardware gains or round tangents."""
        grid, ideal_dev, field = _actuator_setup()
        gains = jnp.ones(ideal_dev.command.size).at[3].set(0.5)
        _, device, _ = _actuator_setup(actuator_gains=gains, dac_step_nm=2.0)
        focal = PixelGrid.focal(32, 0.5, Frame(WL, 1.0, "circumscribed"))
        fxg, fyg = map(np.asarray, focal.coordinates())
        mask = jnp.asarray((np.abs(fxg - 3.0) < 0.8) & (np.abs(fyg) < 0.8))

        arm = OpticalPath((Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),))
        split = BeamSplitter.energy(0.0, grid=grid, plane=PlaneKind.PUPIL)

        def system_for(screen):
            return OpticalSystem(
                OpticalPath((Stage("dm", screen),)),
                split,
                (Branch("science", "transmit", arm),),
            )

        ideal, hardware = system_for(ideal_dev), system_for(device)
        ideal_path, _ = ideal.as_channel_path("science")
        hardware_path, _ = hardware.as_channel_path("science")
        g_ideal = DarkZoneModel.build(ideal_path, 0, mask, jacobian_field=field).g_dz
        g_hw = DarkZoneModel.build(hardware_path, 0, mask, jacobian_field=field).g_dz
        assert jnp.max(jnp.abs(g_ideal[:, 3])) > 1e-6
        np.testing.assert_allclose(g_hw, g_ideal * gains, atol=1e-12)
        shared = linearize_shared(hardware, field, wavelength_nm=WL, shared_stage="dm")
        np.testing.assert_allclose(
            shared["science"].g_shared[:, mask].T, g_hw, atol=1e-12
        )

    @pytest.mark.float64_only(reason="wavefront-control command Jacobian")
    def test_dead_actuator_ignores_command_and_zeroes_jacobian(self):
        n = ActuatorDM.build(
            PixelGrid.pupil(24), n_across=8, pitch=0.125, wavelength_nm=WL
        ).command.size
        gains = jnp.ones(n).at[3].set(0.0)
        grid, device, field = _actuator_setup(actuator_gains=gains)
        poke_dead = device.with_command(jnp.zeros(n).at[3].set(50.0))
        flat = device.with_command(jnp.zeros(n))
        assert jnp.allclose(poke_dead(field).data, flat(field).data)

        focal = PixelGrid.focal(32, 0.5, Frame(WL, 1.0, "circumscribed"))
        fxg, fyg = map(np.asarray, focal.coordinates())
        mask = jnp.asarray((np.abs(fxg - 3.0) < 0.8) & (np.abs(fyg) < 0.8))
        path = OpticalPath(
            stages=(
                Stage("dm", device),
                Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),
            )
        )
        model = DarkZoneModel.build(path, 0, mask, jacobian_field=field)
        col = model.g_dz[:, 3]
        others = jnp.delete(model.g_dz, 3, axis=1)
        assert float(jnp.max(jnp.abs(col))) < 1e-14 * float(jnp.max(jnp.abs(others)))

    def test_stuck_actuator_offset_applies_without_command(self):
        n = 64
        offsets = jnp.zeros(n).at[5].set(30.0)
        _grid, device, field = _actuator_setup(
            actuator_gains=jnp.ones(n).at[5].set(0.0), actuator_offsets_nm=offsets
        )
        flat_cmd = device.with_command(jnp.zeros(n))
        ideal = _ideal_screen(device, offsets)
        assert jnp.allclose(flat_cmd(field).data, ideal(field).data)
        # commanding the stuck actuator changes nothing
        poke_stuck = device.with_command(jnp.zeros(n).at[5].set(80.0))
        assert jnp.allclose(poke_stuck(field).data, flat_cmd(field).data)

    def test_clip_enforces_the_per_actuator_stroke_limit(self):
        _grid, device, _field = _actuator_setup(stroke_limit_nm=3.0)
        wild = jnp.linspace(-10.0, 10.0, device.command.size)
        clipped = device.clip(wild)
        assert float(jnp.max(jnp.abs(clipped))) <= 3.0
        # No limit -> identity.
        _, free, _ = _actuator_setup()
        np.testing.assert_array_equal(np.asarray(free.clip(wild)), np.asarray(wild))

    def test_centers_are_the_lattice_centers(self):
        _grid, device, _field = _actuator_setup()
        assert device.centers.shape == (device.command.size, 2)
        np.testing.assert_array_equal(
            np.asarray(device.centers), np.asarray(device.basis.centers)
        )

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="dac_step_nm"):
            _actuator_setup(dac_step_nm=-1.0)
        with pytest.raises(ValueError, match="stroke_limit_nm"):
            _actuator_setup(stroke_limit_nm=0.0)
        with pytest.raises(ValueError, match="actuator_gains"):
            _actuator_setup(actuator_gains=jnp.ones(3))
        with pytest.raises(ValueError, match="actuator_offsets_nm"):
            _actuator_setup(actuator_offsets_nm=jnp.ones(3))

    def test_hardware_device_jits_and_differentiates(self):
        _grid, device, _field = _actuator_setup(
            dac_step_nm=2.0, actuator_gains=jnp.ones(64).at[2].set(0.0)
        )
        command = jnp.linspace(-3.0, 3.0, 64)

        def opd(c):
            return device.with_command(c).opd()

        jitted = jax.jit(opd)(command)
        np.testing.assert_allclose(np.asarray(jitted), np.asarray(opd(command)))
        column = jax.jit(jax.jacfwd(opd))(command)
        assert float(jnp.max(jnp.abs(column[..., 2]))) == 0.0
        assert float(jnp.max(jnp.abs(column[..., 3]))) > 0.5


class TestInfluenceBasisMethod:
    @pytest.mark.parametrize("npix", [16, 64])
    def test_dense_stack_matches_the_surface(self, npix):
        """The stack contracted with a command is the surface, edges included
        (a 12-across lattice fills the grid; at npix 16 the Gaussian is also
        coarsely sampled). Four roundings per term on the unsigned norm.
        """
        grid = PixelGrid.pupil(npix)
        n = 12
        lattice = ActuatorLattice.build(grid, n_across=n, pitch=1.0 / n)
        basis = lattice.influence_basis(grid)
        assert basis.B.shape == (n * n, npix, npix)
        assert basis.coeffs.shape == (n * n,)
        command = jnp.asarray(np.random.default_rng(1).normal(size=n * n))
        dense = np.asarray(jnp.tensordot(command, basis.B, axes=1))
        surface = np.asarray(lattice.surface(command))
        scale = np.linalg.norm(
            np.tensordot(np.abs(np.asarray(command)), np.asarray(basis.B), axes=1)
        )
        assert np.linalg.norm(dense - surface) <= roundoff(
            scale, n_ops=8 * (n * n + 2), dtype=surface.dtype
        )

    def test_unit_poke_and_coupling_parameterization_are_exact(self):
        """The influence function is coupling**((r/pitch)**2), peak one: check
        the sampled mode against the analytic form at the pixel nearest a
        neighboring actuator. The dyadic distances are exact. Allow log,
        product, exp and the final storage rounding.
        """
        grid = PixelGrid.pupil(64)
        coupling, n = 0.12, 8
        lattice = ActuatorLattice.build(
            grid, n_across=n, pitch=1.0 / n, coupling=coupling
        )
        basis = lattice.influence_basis(grid)
        centers = np.asarray(lattice.centers)
        pitch = 1.0 / n
        coords = np.asarray(grid.coordinates().x[0])
        k = 0
        neighbor = centers[k] + np.asarray([pitch, 0.0])
        ix = int(np.argmin(np.abs(coords - neighbor[0])))
        iy = int(np.argmin(np.abs(coords - neighbor[1])))
        probe = np.asarray([coords[ix], coords[iy]])
        r2 = float(np.sum((probe - centers[k]) ** 2))
        expected = coupling ** (r2 / pitch**2)
        value = float(np.asarray(basis.B[k])[iy, ix])
        assert abs(value - expected) <= roundoff(expected, n_ops=4, dtype=basis.B.dtype)
        assert coupling ** (pitch**2 / pitch**2) == pytest.approx(coupling)
        # Peak-normalized: a unit coefficient pokes ~1 nm at the actuator.
        assert 0.9 < float(jnp.max(basis.B[0])) <= 1.0 + 1e-12

    def test_flat_poke_is_flat_in_the_interior(self):
        """Equal pokes on all actuators give a uniform interior surface."""
        grid = PixelGrid.pupil(64)
        n = 10
        lattice = ActuatorLattice.build(grid, n_across=n, pitch=1.0 / n)
        surface = np.asarray(lattice.surface(5.0 * jnp.ones(n * n)))
        xg, yg = map(np.asarray, grid.coordinates())
        values = surface[np.hypot(xg, yg) < 0.3]
        assert np.std(values) / np.mean(values) < 0.05

    def test_rejects_a_grid_of_another_size(self):
        lattice = ActuatorLattice.build(PixelGrid.pupil(16), n_across=4, pitch=0.2)
        with pytest.raises(ValueError, match="does not match the lattice grid"):
            lattice.influence_basis(PixelGrid.pupil(32))

    def test_rejects_a_grid_of_another_step(self):
        grid = PixelGrid.pupil(16)
        lattice = ActuatorLattice.build(grid, n_across=4, pitch=0.2)
        other = PixelGrid.regular((16, 16), 2.0 / 16, "pupil_diameter")
        assert other.shape == grid.shape
        with pytest.raises(ValueError, match="step"):
            lattice.influence_basis(other)

    def test_rejects_a_grid_of_another_center(self):
        """Fails if the basis accepts a grid with a shifted optical axis."""
        grid = PixelGrid.pupil(16)
        lattice = ActuatorLattice.build(grid, n_across=4, pitch=0.2)
        shifted = replace(grid, center_x=grid.center_x + 0.5)
        with pytest.raises(ValueError, match="center"):
            lattice.influence_basis(shifted)


class TestActuatorDMSeams:
    def test_at_wavelength_keeps_the_hardware(self):
        """Fails if the constructor parameter names differ from the fields
        (``dataclasses.replace`` passes the field names)."""
        gains = jnp.ones(64).at[1].set(0.0)
        _grid, device, _field = _actuator_setup(
            actuator_gains=gains, dac_step_nm=2.0, stroke_limit_nm=5.0
        )
        moved = device.at_wavelength(600.0)
        assert isinstance(moved, ActuatorDM)
        assert moved.dac_step_nm == 2.0 and moved.stroke_limit_nm == 5.0
        np.testing.assert_array_equal(
            np.asarray(moved.actuator_gains), np.asarray(gains)
        )
        command = jnp.linspace(-3.0, 3.0, 64)
        np.testing.assert_array_equal(
            np.asarray(moved.surface(command)), np.asarray(device.surface(command))
        )

    def test_surface_applies_the_hardware_response(self):
        """Fails if ``surface`` skips quantization, gains or offsets."""
        gains = jnp.ones(64).at[7].set(0.5)
        offsets = jnp.zeros(64).at[9].set(4.0)
        _grid, device, _field = _actuator_setup(
            actuator_gains=gains, actuator_offsets_nm=offsets, dac_step_nm=2.0
        )
        command = jnp.linspace(-7.3, 7.3, 64)
        np.testing.assert_array_equal(
            np.asarray(device.surface(command)),
            np.asarray(device.with_command(command).opd()),
        )
        ideal = device.basis.surface(command)
        assert not np.allclose(np.asarray(device.surface(command)), np.asarray(ideal))

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite_hardware_limits_are_refused(self, bad):
        with pytest.raises(ValueError, match="dac_step_nm"):
            _actuator_setup(dac_step_nm=bad)
        with pytest.raises(ValueError, match="stroke_limit_nm"):
            _actuator_setup(stroke_limit_nm=bad)

    def test_lattice_builds_and_evaluates_in_float32(self):
        """Fails if the far Gaussian tail underflows a float32 leaf. Runs in
        a fresh interpreter with x64 off: 24 across on 64 pixels has samples
        below the smallest float32."""
        code = (
            "import jax, jax.numpy as jnp, numpy as np\n"
            "assert not jax.config.jax_enable_x64\n"
            "from optixstuff.grids import PixelGrid\n"
            "from tiptilt.dm import ActuatorLattice\n"
            "grid = PixelGrid.pupil(64)\n"
            "lat = ActuatorLattice.build(grid, n_across=24, pitch=1.0 / 24)\n"
            "assert lat.gx.dtype == jnp.float32\n"
            "c = jnp.asarray(np.random.default_rng(0).normal(size=576), jnp.float32)\n"
            "dense = jnp.tensordot(c, lat.influence_basis(grid).B, axes=1)\n"
            "assert np.allclose(lat.surface(c), dense, atol=1e-5)\n"
        )
        env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
        done = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
