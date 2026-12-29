"""Atmospheric turbulence: von Karman / Kolmogorov phase screens and frozen flow.

The ground half of the wavefront program. A phase screen is a sum of waves whose
strength follows the von Karman power spectrum of phase

    Phi_phi(f) = 0.0229 r0^(-5/3) (f^2 + (1/L0)^2)^(-11/6)

Two sums make a screen. Waves that fit into a square of three times its width are those
of a Fourier transform, one for each cell of the plane of frequencies. So the halo of an
image has a speckle in every lambda/D. The slower waves, most of the spectrum, are even
in the logarithm of the frequency. They bring the structure function to the Kolmogorov
law ``6.88 (r/r0)^(5/3)`` within 3 percent, from one sample to the width of the screen.
The transform alone has 0.8 to 0.3 of it. Frozen flow reads the same waves farther
upwind: by the hypothesis of Taylor the pattern moves and does not change (it does not
boil). Screens are delivered as OPD
maps in nanometers, the same unit contract a ``physicaloptix.PhaseScreen`` and the mode
bases carry, so turbulence rides the same propagation and control path as the space
case.
"""

import itertools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf

# Steps in the logarithm of the slow frequencies and in their direction, one wave each.
_RINGS, _DIRECTIONS = 48, 12


def _flow(key, npix, dx_m, r0_m, wavelength_nm, l0_m, moved_px):
    """OPD in nm of one pattern, moved by each ``(x, y)`` of ``moved_px``."""
    moved_px = np.asarray(moved_px, float)
    # The fast waves come back after this many samples, which no window sees.
    nx, ny = (3 * npix + math.ceil(np.ptp(way)) for way in moved_px.T)
    # Python and NumPy scalars must give the same strong signature.
    dx_m, r0_m, l0_m = (
        None if x is None else as_float_leaf(x) for x in (dx_m, r0_m, l0_m)
    )
    phase = _draw(key, npix, (nx, ny), dx_m, r0_m, l0_m, jnp.asarray(moved_px))
    return phase * (wavelength_nm / (2.0 * jnp.pi))


@eqx.filter_jit
def _draw(key, npix, period, dx_m, r0_m, l0_m, moved_px):
    """Phase in rad of one pattern, whose fast waves have a period in samples.

    The value of each slow wave in the middle of the first screen is taken out, because
    the slowest are a million times stronger than what they do to a screen.
    """
    outer = 0.0 if l0_m is None else (1.0 / l0_m) ** 2
    nx, ny = period

    def power(f_squared):
        f_squared = f_squared / dx_m**2 + outer
        return 0.0229 * r0_m ** (-5.0 / 3.0) * f_squared ** (-11.0 / 6.0)

    # A cell takes the mean over it of what its waves add to a slope, and what the
    # samples fold into it.
    fx, fy = (np.fft.fftfreq(n) for n in period)
    middle = fx**2 + fy[:, None] ** 2
    middle[0, 0] = 1.0
    inside, share = np.polynomial.legendre.leggauss(2)
    sides = list(zip(inside / 2, share / 2, strict=True))
    # The zero cell is long and narrow on a long wind track. Use a
    # circular low-frequency band resolved in both directions instead
    # of assigning whole strips of oblique waves to an axis.
    high = 2 / min(nx, ny) if nx != ny else 1 / math.sqrt(math.pi * nx * ny)
    total = 0.0
    for (u, wide), (v, height) in itertools.product(sides, sides):
        f_squared = (fx + u / nx) ** 2 + (fy[:, None] + v / ny) ** 2
        share = wide * height * (f_squared >= high**2)
        total = total + share * f_squared / middle * power(f_squared)
    for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        total = total + power((fx + a) ** 2 + (fy[:, None] + b) ** 2)
    each = jnp.sqrt(total * (nx * ny)).at[0, 0].set(0.0)
    fast_key, places, amplitudes = jax.random.split(key, 3)
    real, imag = jax.random.normal(fast_key, (2, ny, nx))
    fast = (real + 1j * imag) * each / dx_m

    # The slow waves fill the low-frequency disk. Each has a random
    # place in a ring and a sector, so that the mean over many screens is the integral.
    low = 1e-7 / npix  # waves a sample
    width = math.log(high / low) / _RINGS
    rings, sectors = jax.random.uniform(places, (2, _RINGS, _DIRECTIONS))
    f = low * jnp.exp(width * (jnp.arange(_RINGS)[:, None] + rings))
    angle = jnp.pi / _DIRECTIONS * (jnp.arange(_DIRECTIONS) + sectors)
    sd = jnp.sqrt(power(f**2) * 2 * jnp.pi / _DIRECTIONS * width) * f / dx_m
    real, imag = jax.random.normal(amplitudes, (2, _RINGS, _DIRECTIONS))
    wave = ((real + 1j * imag) * sd).ravel()
    turns = 2j * jnp.pi * jnp.stack([f * jnp.cos(angle), f * jnp.sin(angle)])
    at = jnp.arange(npix) - (npix - 1) / 2

    def screen(shift):
        back = [jnp.exp(-2j * jnp.pi * f * shift[i]) for i, f in enumerate((fx, fy))]
        near = jnp.fft.ifft2(fast * back[0] * back[1][:, None]).real[:npix, :npix]
        x, y = (
            jnp.expm1(jnp.outer(at - s, turn.ravel()))
            for s, turn in zip(shift, turns, strict=True)
        )
        # The real part of the sum of wave * ((1 + x) * (1 + y) - 1).
        both = (y * wave) @ x.T + (x @ wave) + (y @ wave)[:, None]
        return near + both.real

    screens = jax.lax.map(screen, moved_px)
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
    return _flow(key, npix, dx_m, r0_m, wavelength_nm, l0_m, np.zeros((1, 2)))[0]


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
            right and to higher rows. Any part of a pixel will do. Known numbers, since
            the length of the way sets how many waves are drawn. A key gives one pattern
            for each length.
        l0_m: Outer scale (meters); ``None`` is pure Kolmogorov.

    Returns:
        An ``(n_frames, npix, npix)`` OPD sequence in nanometers. The mean of the first
        frame is zero.
    """
    moved_px = np.arange(n_frames)[:, None] * np.array(shift_px, float)
    return _flow(key, npix, dx_m, r0_m, wavelength_nm, l0_m, moved_px)
