"""Low-order sensing on a forked pickoff arm.

A pointing / low-order loop needs no field access: a fraction of the beam is
split off ahead of the science instrument, imaged onto a camera, and the
image's LINEAR intensity response to the corrector's modes is calibrated once
(a response matrix about the operating point, taken through a forked
``OpticalSystem``). With its rows, ``priorities.Gaussian.given`` turns an image
back into coefficients and their errors, which an integrator can hold against
line-of-sight jitter and low-order drift while the science arm observes.

Even modes (focus and up) have no first-order intensity signature in an
in-focus image, so the sensor arm carries a static DEFOCUS BIAS -- the
standard defocused low-order sensor. The flight-style variant that senses
the light rejected by the coronagraph focal-plane mask needs a re-imaging
relay element and remains a follow-on; it exercises the same seams built
here (the fork and the response matrix).
"""

import jax
import jax.numpy as jnp
from hwoutils.precision import require_float64
from physicaloptix import PhaseScreen


def lowfs_calibrate(system, input_field, *, arm, stage):
    """Reference image and response matrix of an arm's intensity to a stage.

    Linearizes the named sensing arm's camera intensity about the current
    coefficients of the named trunk ``PhaseScreen`` (via ``jax.jacfwd``) --
    the response-matrix calibration of a low-order wavefront sensor.
    Calibrating against the corrector stage makes the reconstructed
    coefficients directly commandable; any aberration sharing the mode
    shapes (a jitter carrier upstream) is sensed in the same units.

    Args:
        system: The forked ``OpticalSystem`` in its calibration state.
        input_field: The entrance field.
        arm: Branch name of the sensing camera.
        stage: Trunk stage name of the ``PhaseScreen`` to calibrate against.

    Returns:
        ``(reference, response)``: the operating-point image, shape
        ``(ny, nx)``, and the ``(n_pixels, n_modes)`` intensity response.

    Raises:
        KeyError: If ``arm`` or ``stage`` does not name a branch / trunk stage.
        TypeError: If the named stage is not a ``PhaseScreen``.
    """
    require_float64("lowfs_calibrate", system, input_field)
    system.branch(arm)
    op = system.trunk.stage(stage)
    if not isinstance(op, PhaseScreen):
        raise TypeError(f"calibration stage {stage!r} is not a PhaseScreen")
    base = op.command

    def image_of(coeffs):
        updated = system.with_commands(trunk={stage: coeffs})
        outputs, _ = updated.propagate(input_field)
        return jnp.abs(outputs[arm].data) ** 2

    reference = image_of(base)
    jacobian = jax.jacfwd(image_of)(base)  # (ny, nx, n_modes)
    return reference, jacobian.reshape(-1, base.shape[0])


__all__ = ["lowfs_calibrate"]
