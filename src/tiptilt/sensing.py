"""Probes that show the field on a detector, which records only its square.

The mirror adds a known field in one frame and its opposite in the next. The
difference of the two frames is ``4 Re(conj(E) p)``, linear in the field ``E`` (Give'on
2011, Groff 2016). So a normal belief about ``E`` meets linear data, and
``priorities.Gaussian.given`` gives the field of each pixel and its error. For raw
frames with any probes see :func:`tiptilt.dark_hole.sense_field`.
"""

import jax
import jax.numpy as jnp
from hwoutils.precision import require_float64
from physicaloptix import ModeBasis


def probe_set(basis, *, amplitude_nm, light, n_probes=3, seed=0):
    """Deformable-mirror probe commands for pairwise field estimation.

    Each probe is a fixed pseudo-random combination of the deformable mirror's
    modes, scaled so its wavefront error is ``amplitude_nm`` RMS. A random
    combination of the band-limited control modes spreads the probe field over
    the whole controllable region, and several probes give the per-pixel
    quadrature diversity an estimate needs (``n_probes >= 2``, three or more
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
        With several mirrors, set the commands of the others to zero.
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
        probes.append(coeffs * (amplitude_nm / rms))
    return probes
