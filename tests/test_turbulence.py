"""Tests for the von Karman / Kolmogorov atmospheric phase-screen generator."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testbudget import compiles
from scipy.special import gamma, kv

from tiptilt.turbulence import frozen_flow_sequence, von_karman_screen

WL = 500.0


def _structure_function(screens, dx_m, seps_px):
    """Ensemble phase structure function D(r) = <[phi(x+r) - phi(x)]^2> along x."""
    arr = np.asarray(screens)  # (n_real, npix, npix), OPD in nm
    phase = arr * (2 * np.pi / WL)  # radians
    out = []
    for sep in seps_px:
        diff = phase[:, :, sep:] - phase[:, :, :-sep]
        out.append(diff.var() + diff.mean() ** 2)  # <diff^2>
    return np.array(seps_px) * dx_m, np.array(out)


class TestVonKarmanScreen:
    def test_screen_is_real_and_zero_mean(self):
        """Fails if a host scalar changes the program or adds piston."""
        key = jax.random.PRNGKey(0)
        screen = von_karman_screen(key, npix=256, dx_m=0.02, r0_m=0.2, wavelength_nm=WL)
        before = len(compiles.fingerprint_log())
        again = von_karman_screen(key, 256, 0.02, np.float64(0.2), WL, l0_m=None)
        assert len(compiles.fingerprint_log()) == before
        np.testing.assert_array_equal(again, screen)
        assert screen.shape == (256, 256)
        assert not jnp.iscomplexobj(screen)  # OPD is real
        assert abs(float(jnp.mean(screen))) < 1e-6 * float(jnp.std(screen))  # no piston

    @pytest.mark.medium(reason="1000 screens of each spectrum")
    @pytest.mark.parametrize("outer_m", [None, 5.0])
    def test_structure_function_is_the_law_up_to_the_width(self, outer_m):
        """Fails if a screen lacks the part of the spectrum that is wider than itself.

        It has as much along one diagonal as along the other.

        1000 screens of 6.4 m, along both axes, from 0.1 to 6.3 m, against the closed
        forms of Kolmogorov, and of von Karman with an outer scale of 5 m. The mean
        scatters by up to 4 percent at the widest, so the seed is part of the test.
        """
        size, dx_m, r0_m = 64, 0.1, 0.15
        gaps = np.array([1, 2, 4, 16, 32, 50, 63])

        def squares(key):
            phase = von_karman_screen(key, size, dx_m, r0_m, WL, outer_m)
            phase = phase * 2 * jnp.pi / WL
            across = phase[32:, 32:] - phase[:-32, :-32]
            other = phase[32:, :-32] - phase[:-32, 32:]
            even = jnp.stack(
                [
                    (
                        jnp.mean((phase[:, g:] - phase[:, :-g]) ** 2)
                        + jnp.mean((phase[g:] - phase[:-g]) ** 2)
                    )
                    / 2
                    for g in gaps
                ]
            )
            return even, jnp.array([jnp.mean(across**2), jnp.mean(other**2)])

        keys = jax.random.split(jax.random.key(0), 1000)
        even, diagonals = jax.lax.map(squares, keys)
        found, (one, two) = jnp.mean(even, axis=0), jnp.mean(diagonals, axis=0)
        np.testing.assert_allclose(one, two, rtol=0.15)
        r = gaps * dx_m
        law = 6.88 * (r / r0_m) ** (5 / 3)
        if outer_m is not None:
            x = 2 * np.pi * r / outer_m
            law = (
                (outer_m / r0_m) ** (5 / 3)
                * (2 ** (1 / 6) * gamma(11 / 6) / np.pi ** (8 / 3))
                * (24 / 5 * gamma(6 / 5)) ** (5 / 6)
                * (gamma(5 / 6) / 2 ** (1 / 6) - x ** (5 / 6) * kv(5 / 6, x))
            )
        np.testing.assert_allclose(found, law, rtol=0.05)

    def test_the_halo_behind_one_screen_is_full_of_speckles(self):
        """Fails if a screen is a sum of few waves, whose halo is a few bright spots.

        The light in each cell of lambda/D behind many waves is that of a random walk:
        its mean square is twice the square of its mean, and 9.5 percent of the cells
        hold less than a tenth of the mean.
        """
        size = 64
        keys = jax.random.split(jax.random.key(5), 40)
        screens = jax.lax.map(
            lambda k: von_karman_screen(k, size, 0.05, 0.15, WL), keys
        )
        y, x = np.indices((size, size)) - (size - 1) / 2
        r = np.minimum(np.hypot(x, y) / size, 0.5)
        light = np.abs(np.fft.fft2(np.asarray(screens) * np.cos(np.pi * r) ** 2)) ** 2
        f = np.fft.fftfreq(size) * size
        far = np.hypot(f, f[:, None])
        ring = (far > 8) & (far < 28)
        light = light[:, ring] * far[ring] ** (11 / 3)
        light = light / light.mean()
        assert abs(np.mean(light**2) - 2) < 0.2
        assert abs(np.mean(light < 0.1) - 0.095) < 0.02

    def test_structure_function_scales_with_r0(self):
        """Halving r0 raises D(r) by 2^(5/3) (the r0^-5/3 dependence)."""
        key = jax.random.PRNGKey(2)
        keys = jax.random.split(key, 40)

        def ensemble_d(r0):
            screens = jnp.stack(
                [von_karman_screen(k, 64, 0.01, r0, WL, l0_m=50.0) for k in keys]
            )
            _, d = _structure_function(screens, 0.01, [8])
            return d[0]

        ratio = ensemble_d(0.1) / ensemble_d(0.2)
        np.testing.assert_allclose(ratio, 2.0 ** (5.0 / 3.0), rtol=0.15)


@pytest.mark.parametrize("wind", [(3.0, -2.0), (-3.0, 2.0)])
def test_wind_moves_one_pattern(wind):
    """Fails if the wind bends the pattern, blows the other way or skips half a pixel.

    Each frame is the one before it, moved by the wind along both axes. Two steps of
    half the wind, which are parts of a pixel, are one step of it.
    """

    def frames(count, wind):
        settings = dict(npix=64, dx_m=0.02, r0_m=0.2, wavelength_nm=WL)
        key = jax.random.key(3)
        return np.asarray(
            frozen_flow_sequence(key, **settings, n_frames=count, shift_px=wind)
        )

    now, after = frames(2, wind)
    x, y = map(int, wind)
    still = np.s_[max(0, -y) : 64 - max(0, y), max(0, -x) : 64 - max(0, x)]
    moved = np.s_[max(0, y) : 64 + min(0, y), max(0, x) : 64 + min(0, x)]
    size = np.abs(now).max()
    np.testing.assert_allclose(after[moved], now[still], atol=1e-12 * size)
    half = frames(3, (0.5 * wind[0], 0.5 * wind[1]))
    np.testing.assert_allclose(half[2], after, atol=1e-12 * size)
    assert np.abs(half[1] - now).max() > 1e-3 * size


def test_kolmogorov_slope():
    """For fixed noise the amplitude scales as r0 to the power -5/6."""

    def sample(r):
        return von_karman_screen(jax.random.PRNGKey(10), 8, 0.1, r, 550.0)[1, 1]

    np.testing.assert_allclose(
        jax.grad(sample)(0.2), -5 * sample(0.2) / (6 * 0.2), rtol=2e-5
    )


@pytest.mark.medium(reason="1024 independent frozen screens with a long wind")
def test_long_wind_preserves_transverse_structure():
    """Fails if lengthening the path removes power across the wind.

    The Kolmogorov structure at seven samples has at most sqrt(2/1024)
    relative standard error. Allow four standard errors with a fixed seed.
    """
    keys = jax.random.split(jax.random.key(0), 1024)

    def across(key):
        screens = frozen_flow_sequence(
            key, 8, 0.1, 0.15, WL, n_frames=2, shift_px=(192, 0)
        )
        phase = screens[0] * (2 * jnp.pi / WL)
        return jnp.mean((phase[-1] - phase[0]) ** 2)

    measured = jax.lax.map(across, keys).mean()
    expected = 6.88 * (0.7 / 0.15) ** (5 / 3)
    np.testing.assert_allclose(measured, expected, rtol=4 * np.sqrt(2 / len(keys)))
