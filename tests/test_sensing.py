"""Tests of probes, and of the field and its error that they give."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from physicaloptix import ModeBasis
from priorities import Factor, Gaussian

from tiptilt.sensing import probe_set

pytestmark = pytest.mark.float64_only(reason="wavefront sensing for control")


def test_probes_have_their_size_under_the_light():
    """Fails if a cell without light counts toward the size of a probe, or if all probes
    are one. Fails also if a dark pupil or a zero response yields a command.

    Two maps of 1 and 3 nm under the light, and of 1e200 nm in the dark, whose square
    overflows. Without a pupil every cell counts alike.
    """
    light = jnp.array([[1.0, 1.0], [1.0, 0.0]])
    near = jnp.array([[[1.0, -1.0], [1.0, 0.0]], [[3.0, 3.0], [-3.0, 0.0]]])
    basis = ModeBasis(jnp.where(light > 0, near, 1e200), jnp.zeros(2))
    probes = jnp.stack(probe_set(basis, amplitude_nm=2.0, light=light))
    assert np.linalg.matrix_rank(probes) == 2
    maps = np.tensordot(probes, near, axes=1)
    np.testing.assert_allclose(np.mean(maps**2, axis=(1, 2)), 3 / 4 * 4.0, rtol=1e-12)
    even = ModeBasis(jnp.ones((1, 2, 2)), jnp.zeros(1))
    commands = eqx.filter_jit(probe_set)
    with pytest.raises(RuntimeError, match="light"):
        commands(even, amplitude_nm=2.0, light=jnp.zeros_like(light), n_probes=1)
    blind = ModeBasis((1 - light)[None], jnp.zeros(1))
    with pytest.raises(RuntimeError, match="RMS"):
        commands(blind, amplitude_nm=2.0, light=light, n_probes=1)
    (probe,) = probe_set(even, amplitude_nm=2.0, light=None, n_probes=1)
    np.testing.assert_allclose(jnp.abs(probe), [2.0], rtol=1e-12)


PARTS = ("re", "im")


def _learn(belief, probe, difference, sd):
    """Return what is known of the field of a pixel after one pair of frames.

    The mirror adds the field ``probe`` in one frame and its opposite in the other. The
    difference of the two is ``4 Re(conj(field) probe)`` with a noise of ``sd``.
    """
    row = 4 * jnp.stack([probe.real, probe.imag]) / sd
    seen = Factor(PARTS, jnp.zeros(2), row[None], difference[None] / sd, 0.0)
    return belief.given(seen)[0]


def _wait(belief, change, sd):
    """Return the belief after a known change of the field and an unknown one."""
    mean = belief.mean + jnp.stack([change.real, change.imag])
    root = jnp.hstack([belief.root, sd * jnp.eye(2)])
    return Gaussian(PARTS, mean, root).select(PARTS)


def _complex(key, *shape):
    real, imag = jax.random.normal(key, (2, *shape))
    return real + 1j * imag


@pytest.mark.parametrize("moves", [False, True])
def test_a_field_errs_by_what_the_belief_says(moves):
    """Fails if a stated error is not the real one, or a dark pixel stops the others.

    One pair of probes in each of 12 steps, for 40 pixels of 500 fields. The field
    rests, or it moves by a known change and by a random step of a tenth of its size.
    The first pair says nothing about one part of the field. One pixel gets no light
    from any probe and has to keep what was known before, with that error. The mean
    square of 1,000 to 460,000 errors over their stated size is 1.
    """
    scale, noise, steps, pixels = 1e-4, 3e-8, 12, 40
    keys = jax.random.split(jax.random.key(0), 3)
    probes = 1e-3 * _complex(keys[0], steps, pixels).at[:, 7].set(0.0)
    step_sd = 0.1 * scale if moves else 0.0

    def night(key):
        first, rest = jax.random.split(key)

        def step(carry, item):
            field, belief = carry
            probe, key = item
            one, two, three = jax.random.split(key, 3)
            change = scale * moves * _complex(one, pixels)
            field = field + change + step_sd * _complex(two, pixels)
            light = noise * jax.random.normal(three, (pixels,))
            difference = 4 * (field.conj() * probe).real + light
            belief = jax.vmap(_wait, (0, 0, None))(belief, change, step_sd)
            belief = jax.vmap(_learn, (0, 0, 0, None))(belief, probe, difference, noise)
            miss = belief.mean - jnp.stack([field.real, field.imag], axis=-1)
            return (field, belief), (miss, jnp.linalg.norm(belief.root, axis=-1))

        start = Gaussian(PARTS, jnp.zeros(2), scale * jnp.eye(2))
        start = jax.tree.map(lambda x: jnp.tile(x, (pixels, *[1] * x.ndim)), start)
        carry = scale * _complex(first, pixels), start
        return jax.lax.scan(step, carry, (probes, jax.random.split(rest, steps)))[1]

    miss, sd = jax.lax.map(night, jax.random.split(keys[1], 500))
    ratio, dark = (miss / sd) ** 2, jnp.arange(pixels) == 7
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(ratio[:, :, ~dark])), 1, atol=0.02)
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(ratio[:, :, dark])), 1, atol=0.05)
    known = scale * jnp.sqrt(1 + 0.01 * moves * jnp.arange(1, steps + 1))
    np.testing.assert_allclose(sd[0, :, 7, 0], known, rtol=1e-12)
    # Two pairs give both parts of the field, and one does not.
    assert jnp.median(sd[0, 0, ~dark].max(axis=-1)) > 0.5 * scale
    assert jnp.median(sd[0, 1, ~dark].max(axis=-1)) < 0.2 * scale
