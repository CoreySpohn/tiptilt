"""Atmospheric turbulence: von Karman / Kolmogorov phase screens and frozen flow.

The ground half of the wavefront program. A phase screen is a sum of waves whose
strength follows the von Karman power spectrum of phase

    Phi_phi(f) = 0.0229 r0^(-5/3) (f^2 + (1/L0)^2)^(-11/6)

The frequencies are even in the logarithm, from far below one wave across the screen
to one wave a sample. So a screen keeps the slow part of the spectrum, most of which is
wider than the screen, and the structure function follows the Kolmogorov law
``6.88 (r/r0)^(5/3)`` from one sample to the width of the screen. A sum over the
frequencies of a Fourier transform on the screen has a third of it at a quarter of the
width, and nothing at the width. Frozen flow reads the same waves farther upwind, the
standard Taylor-hypothesis model of a boiling wavefront. Screens are delivered as OPD
maps in nanometers, the same unit contract a ``physicaloptix.PhaseScreen`` and
the mode bases carry, so turbulence rides the same propagation and control path
as the space case.
"""

import jax
import jax.numpy as jnp

# Steps in the logarithm of the frequency and in its direction, one wave in each cell.
_RINGS, _DIRECTIONS = 48, 12


def _flow(key, npix, dx_m, r0_m, wavelength_nm, l0_m, moved_m):
    """OPD in nm of one pattern after it has moved by each ``(x, y)`` of ``moved_m``.

    A wave has a random place in its cell, so that the mean over many screens is the
    integral over the spectrum and not a sum. The value of each wave in the middle of
    the first screen is taken out, because the slowest are a million times stronger than
    what they do to a screen.
    """
    low = 1e-7 / npix  # waves a sample. Below it is 0.6 percent of the law.
    width = jnp.log(1 / low) / _RINGS
    places, amplitudes = jax.random.split(key)
    rings, sectors = jax.random.uniform(places, (2, _RINGS, _DIRECTIONS))
    f = low / dx_m * jnp.exp(width * (jnp.arange(_RINGS)[:, None] + rings))
    angle = jnp.pi / _DIRECTIONS * (jnp.arange(_DIRECTIONS) + sectors)
    outer = 0.0 if l0_m is None else (1.0 / l0_m) ** 2
    psd = 0.0229 * r0_m ** (-5.0 / 3.0) * (f**2 + outer) ** (-11.0 / 6.0)
    sd = jnp.sqrt(psd * 2 * jnp.pi / _DIRECTIONS * width) * f
    real, imag = jax.random.normal(amplitudes, (2, _RINGS, _DIRECTIONS))
    wave = ((real + 1j * imag) * sd).ravel() * (wavelength_nm / (2.0 * jnp.pi))
    turns = 2j * jnp.pi * jnp.stack([f * jnp.cos(angle), f * jnp.sin(angle)])
    at = (jnp.arange(npix) - (npix - 1) / 2) * dx_m

    def screen(shift):
        x, y = (
            jnp.expm1(jnp.outer(at - s, turn.ravel()))
            for s, turn in zip(shift, turns, strict=True)
        )
        # The real part of the sum of wave * ((1 + x) * (1 + y) - 1).
        both = (y * wave) @ x.T + (x @ wave) + (y @ wave)[:, None]
        return both.real

    screens = jax.lax.map(screen, moved_m)
    return screens - jnp.mean(screens[0])


def von_karman_screen(key, npix, dx_m, r0_m, wavelength_nm, l0_m=None):
    """Draw a von Karman atmospheric OPD screen.

    Args:
        key: A JAX PRNG key.
        npix: Screen side length in pixels.
        dx_m: Physical pixel pitch (meters).
        r0_m: Fried parameter (meters) at ``wavelength_nm``.
        wavelength_nm: Wavelength the ``r0`` is measured at; sets the OPD scale.
        l0_m: Outer scale (meters); ``None`` gives the pure Kolmogorov spectrum.

    Returns:
        An ``(npix, npix)`` OPD screen in nanometers (zero-mean, real).
    """
    return _flow(key, npix, dx_m, r0_m, wavelength_nm, l0_m, jnp.zeros((1, 2)))[0]


def frozen_flow_sequence(
    key, npix, dx_m, r0_m, wavelength_nm, *, n_frames, shift_px, l0_m=None
):
    """A frozen-flow OPD sequence: one pattern blown across the aperture.

    Under the Taylor hypothesis the turbulence is a frozen pattern blown past by
    the wind, so each frame is the previous one translated by ``shift_px``.

    Args:
        key: A JAX PRNG key.
        npix: Aperture window side length in pixels.
        dx_m: Physical pixel pitch (meters).
        r0_m: Fried parameter (meters) at ``wavelength_nm``.
        wavelength_nm: Wavelength the ``r0`` is measured at.
        n_frames: Number of frames.
        shift_px: Wind translation per frame in pixels, ``(x, y)``, positive to the
            right and to higher rows. Any part of a pixel will do.
        l0_m: Outer scale (meters); ``None`` is pure Kolmogorov.

    Returns:
        An ``(n_frames, npix, npix)`` OPD sequence in nanometers. The mean of the first
        frame is zero.
    """
    shift_x, shift_y = shift_px
    moved_m = jnp.arange(n_frames)[:, None] * jnp.array([shift_x, shift_y]) * dx_m
    return _flow(key, npix, dx_m, r0_m, wavelength_nm, l0_m, moved_m)
