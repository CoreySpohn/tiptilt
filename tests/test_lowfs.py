"""Tests for the pickoff low-order sensor."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from physicaloptix import OpticalPath, PlaneKind, SampledOptic, Stage
from priorities import Factor, Gaussian
from scenes import pointing_jitter

from tiptilt.lowfs import lowfs_calibrate
from tiptilt.sensing import zwfs_reconstruct

pytestmark = pytest.mark.float64_only(reason="low-order wavefront control")


@pytest.fixture(scope="module")
def scenario():
    return pointing_jitter(npix=16, n_steps=6)


@pytest.fixture(scope="module")
def calibration(scenario):
    p = scenario.params
    reference, response = lowfs_calibrate(
        p["system"], p["input_field"], arm=p["sense"], stage=p["corrector_stage"]
    )
    return p, reference, response


def _fsm_index(system):
    return [stage.name for stage in system.trunk.stages].index("fsm")


def test_calibration_predicts_poked_image(calibration):
    p, reference, response = calibration
    poke = jnp.asarray([2.0, -1.0, 1.5])
    idx = _fsm_index(p["system"])
    optic = p["system"].trunk.stages[idx].op.with_command(poke)
    poked = eqx.tree_at(lambda s: s.trunk.stages[idx].op, p["system"], optic)
    outputs, _ = poked.propagate(p["input_field"])
    image = jnp.abs(outputs[p["sense"]].data) ** 2
    predicted = reference + (response @ poke).reshape(reference.shape)
    rel = jnp.linalg.norm(image - predicted) / jnp.linalg.norm(image - reference)
    assert rel < 0.05


def test_reconstruct_recovers_drift_including_focus(calibration):
    p, reference, response = calibration
    injected = jnp.asarray([3.0, -2.0, 2.0])  # tip, tilt, focus in nm
    idx = [stage.name for stage in p["system"].trunk.stages].index("jitter")
    optic = p["system"].trunk.stages[idx].op.with_command(injected)
    drifted = eqx.tree_at(lambda s: s.trunk.stages[idx].op, p["system"], optic)
    outputs, _ = drifted.propagate(p["input_field"])
    image = jnp.abs(outputs[p["sense"]].data) ** 2
    recovered = zwfs_reconstruct(image, reference, response)
    assert jnp.allclose(recovered, injected, rtol=0.1, atol=0.15)


def test_an_image_gives_the_drift_with_its_error(calibration):
    """Fails if the response fits other modes, or the stated error is not the real one.

    Tip, tilt and focus are normal numbers of 2 nm, and the image has an even noise. The
    mean square of 6,000 errors over their stated size is 1. A real drift of a few nm
    comes back to a tenth, since the image also has its square.
    """
    p, reference, response = calibration
    names, noise = ("tip", "tilt", "focus"), 1e-3 * jnp.abs(response).max()
    known = Gaussian(names, jnp.zeros(3), 2.0 * jnp.eye(3))

    def learn(image):
        change = (image - reference).ravel()
        seen = Factor(names, jnp.zeros(3), response / noise, change / noise, 0.0)
        return known.given(seen)[0]

    @jax.jit
    def trial(key):
        one, two = jax.random.split(key)
        drift = known.sample(one)
        image = reference + (response @ drift).reshape(reference.shape)
        belief = learn(image + noise * jax.random.normal(two, image.shape))
        return (belief.mean - drift) / jnp.linalg.norm(belief.root, axis=1)

    z = jax.lax.map(trial, jax.random.split(jax.random.key(0), 2000))
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(z**2, axis=0)), 1, atol=0.05)

    drift = jnp.array([3.0, -2.0, 2.0])
    drifted = p["system"].with_commands(trunk={p["drift_stage"]: drift})
    seen = jnp.abs(drifted.propagate(p["input_field"])[0][p["sense"]].data) ** 2
    np.testing.assert_allclose(learn(seen).mean, drift, rtol=0.1, atol=0.15)


def test_focus_needs_the_defocus_bias():
    biased = pointing_jitter(npix=16, n_steps=4).params
    unbiased = pointing_jitter(npix=16, n_steps=4, sensor_defocus_nm=0.0).params
    _, r_biased = lowfs_calibrate(
        biased["system"], biased["input_field"], arm="lowfs", stage="fsm"
    )
    _, r_unbiased = lowfs_calibrate(
        unbiased["system"], unbiased["input_field"], arm="lowfs", stage="fsm"
    )
    focus_biased = jnp.linalg.norm(r_biased[:, 2])
    focus_unbiased = jnp.linalg.norm(r_unbiased[:, 2])
    # An in-focus image has no first-order response to an even mode.
    assert focus_unbiased < 1e-6 * focus_biased


def _with_stop(system):
    """The system with a plain (non-commandable) stop ahead of the trunk screens."""
    grid = system.split.grid
    stop = SampledOptic(jnp.ones(grid.shape), grid, PlaneKind.PUPIL)
    trunk = OpticalPath(stages=(Stage("stop", stop), *system.trunk.stages))
    return eqx.tree_at(lambda s: s.trunk, system, trunk)


def test_stage_lookup_error_types(scenario):
    """A missing name is a KeyError and a wrong stage kind is a TypeError."""
    p = scenario.params
    with pytest.raises(TypeError, match="PhaseScreen"):
        lowfs_calibrate(
            _with_stop(p["system"]), p["input_field"], arm="lowfs", stage="stop"
        )
    for arm, stage in (("nope", "fsm"), ("lowfs", "nope")):
        with pytest.raises(KeyError, match="nope"):
            lowfs_calibrate(p["system"], p["input_field"], arm=arm, stage=stage)
