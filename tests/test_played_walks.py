"""Drifts that no stationary law can draw, played through a live optic by the camera."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import prepare
from coronagraphoto.frames import simulate
from coronagraphoto.observation import collect
from optixstuff.history import WavefrontHistory
from test_dark_hole import (
    DRIFT,
    FRAME_S,
    _observatory,
    _optic,
    _sky,
    _visit,
)

from tiptilt.speckle import (
    compose_trajectories,
    creep_trajectory,
    random_walk_trajectory,
)

pytestmark = pytest.mark.float64_only(reason="starlight at 1e-8 of the star")
SKY = {"a": _sky(1e-10)}


def _with_history(optic, times_s, table_nm):
    """The camera of the dark hole on a telescope that went through a table of modes."""
    here = _observatory(optic)
    history = WavefrontHistory(DRIFT, times_s, table_nm, held="linear")
    telescope = type(here.telescope)(here.telescope.area_m2, history=history)
    return type(here)(telescope, here.detectors, here.instruments)


@pytest.mark.medium(reason="24 walks through a live optic, two exposures each")
def test_a_walk_and_a_creep_play_through_a_live_optic():
    """Fails if a drift whose variance grows with time is played as one that is steady.

    A walk spreads by ``rate * t`` and a creep moves on by ``speed * t``, so in an optic
    without errors, whose light is the square of the wavefront, the starlight of an
    exposure around the time ``t`` is ``leak * (rate * t + speed**2 * t**2)``, summed
    over the modes. Two exposures, one and nine hours into the drift, on average over 24
    walks. A stationary drift would give the two one light.
    """
    optic = _optic(0.0)
    times_s = np.arange(0.0, 10.5 * 3600.0, 300.0)
    rate, speed = 1e-7, np.array([2e-6, 0.0])  # nm^2/s and nm/s
    keys = jax.random.split(jax.random.key(4), 24)
    exposures = [_visit(name, t) for name, t in (("early", 3600.0), ("late", 32400.0))]

    def starlight(table_nm, exposure):
        here = _with_history(optic, times_s, table_nm)
        charge = collect(prepare(SKY, here, exposure)).charge.data[0]
        return float(jnp.sum(charge))

    creep = creep_trajectory(speed, times_s=times_s)
    seen = np.array(
        [
            [
                starlight(
                    compose_trajectories(
                        random_walk_trajectory(
                            rate * jnp.eye(2), key=key, times_s=times_s
                        ),
                        creep,
                    ),
                    exposure,
                )
                for exposure in exposures
            ]
            for key in keys
        ]
    )
    # What one nm of each mode leaks, by itself.
    one = [
        starlight(np.tile(unit, (len(times_s), 1)), exposures[0])
        for unit in 0.01 * np.eye(2)
    ]
    leak = np.array(one) / 1e-4
    middle_s = np.array([e.start_s for e in exposures]) + FRAME_S / 2
    square = rate * middle_s[:, None] + speed**2 * middle_s[:, None] ** 2
    np.testing.assert_allclose(seen.mean(axis=0), square @ leak, rtol=0.5)
    assert 6 < seen[:, 1].mean() / seen[:, 0].mean() < 60


def test_frames_follow_a_creep():
    """Fails if a frame holds the wavefront of its start, or of the whole night."""
    optic, times_s = _optic(0.0), np.array([0.0, 4000.0])
    here = _with_history(optic, times_s, creep_trajectory([1e-5, 0.0], times_s=times_s))
    exposure = _visit("one", 2000.0)
    (frame,) = simulate(SKY, here, [exposure], jax.random.key(0), windows=4)
    charge = collect(prepare(SKY, here, exposure)).total().data
    off = np.asarray(frame.data - charge) / np.sqrt(np.asarray(charge) + 1.0)
    assert np.abs(off.mean()) < 0.3 and off.std() < 1.3
