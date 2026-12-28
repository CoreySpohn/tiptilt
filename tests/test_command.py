"""Tests of the one path from a field to a mirror command."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optixstuff.light import Wavefront
from optixstuff.spectral import Band, Quadrature
from optixstuff.star_field import StarField
from physicaloptix import broadcast_to_spectrum
from priorities import Process
from scenes import _ONE, WL, one_mirror, path_field, two_mirrors, wfs_plus_science

from tiptilt import CommandPath

# Commands of the laws that this path replaced, on the same optics.
OLDER = np.load(Path(__file__).parent / "data" / "mode_pins.npz")

double = pytest.mark.float64_only(reason="wavefront control")


def _band(light, half_width, order):
    band = Band(WL * (1 - half_width), WL * (1 + half_width))
    return broadcast_to_spectrum(light, Quadrature.build((band,), order=order))


def _dense(star, field, names, weights):
    """Return the weighted response, one column for each mode, and the field."""
    root = np.sqrt(np.broadcast_to(weights, field.shape))
    rows = root * np.asarray(star.answers(names))
    rows = rows.reshape(len(names), -1).T
    seen = (root * np.asarray(field)).ravel()
    return (
        np.concatenate([rows.real, rows.imag]),
        np.concatenate([seen.real, seen.imag]),
    )


@double
def test_the_path_is_the_dense_solution():
    """Fails if a product, a weight, a channel or a mirror is lost, or a slope is off.

    Two mirrors and two channels, at three wavelengths and at one, with a weight for
    each pixel and channel. The reference is an SVD of the whole matrix in NumPy.
    """
    path, light, mask = two_mirrors()
    names, one = path_field(path, ("dm1", "dm2"), light)
    _, three = path_field(path, ("dm1", "dm2"), _band(light, 0.075, 3))
    star = StarField.linearize(
        lambda nm: jnp.concatenate([one(nm), three(nm)]), names, jnp.zeros(len(names))
    )
    share = np.array([1.0, 0.2, 0.5, 0.3])[:, None, None]
    weights = share * mask * np.random.default_rng(0).uniform(size=mask.shape)
    laid = CommandPath.build(star, star.field, names, weights)
    matrix, field = _dense(star, star.field, names, weights)
    left, sizes, right = np.linalg.svd(matrix, full_matrices=False)
    parts = left.T @ field

    def dense(ridge):
        return -right.T @ (sizes / (sizes**2 + ridge) * parts)

    for ridge in np.array([1e-1, 1e-3, 1e-5]) * sizes[0] ** 2:
        found, wanted = laid.at_ridge(ridge), dense(ridge)
        np.testing.assert_allclose(found, wanted, atol=1e-8 * np.abs(wanted).max())
        light_left = np.sum((field + matrix @ wanted) ** 2)
        np.testing.assert_allclose(laid.light(ridge), light_left, rtol=1e-8)
        command = laid.for_light(light_left)
        got = np.sum((field + matrix @ np.asarray(command)) ** 2)
        np.testing.assert_allclose(got, light_left, rtol=1e-6)
        np.testing.assert_allclose(command, wanted, atol=1e-6 * np.abs(wanted).max())
        step = 1e-4 * light_left
        slope = jax.jacfwd(laid.for_light)(light_left)
        change = laid.for_light(light_left + step) - laid.for_light(light_left - step)
        size = np.abs(slope).max()
        np.testing.assert_allclose(slope, change / (2 * step), atol=1e-5 * size)


@double
def test_a_short_path_says_what_it_misses():
    """Fails if a command that needs more steps comes back in silence.

    Sixty modes whose answers fall from 1 to 1e-4. The complete path is the reference.
    """
    rng = np.random.default_rng(0)
    turns = [np.linalg.qr(rng.normal(size=(n, 60)))[0] for n in (200, 60)]
    matrix = turns[0] * np.geomspace(1, 1e-4, 60) @ turns[1].T
    field = matrix @ rng.normal(size=60) + 1e-3 * rng.normal(size=200)
    full, short = (
        CommandPath.from_map(lambda c: matrix @ c, field, 60, steps=n) for n in (99, 20)
    )
    ridges = np.geomspace(1e-7, 1, 15)
    ends = jax.vmap(lambda r: full.at_ridge(r))(ridges)
    near = jax.vmap(lambda r: short.at_ridge(r, rtol=jnp.inf))(ridges)
    away, bound = np.linalg.norm(near - ends, axis=1), jax.vmap(short.miss_nm)(ridges)
    assert np.all(away <= bound * (1 + 1e-9) + 1e-12)
    # It is the residual of the normal equations, which the whole matrix gives too.
    left = (field + near @ matrix.T) @ matrix + ridges[:, None] * near
    np.testing.assert_allclose(bound * ridges, np.linalg.norm(left, axis=1), atol=1e-13)
    size = np.linalg.norm(near, axis=1)
    settled = bound < 1e-2 * size
    assert settled[-1] and not settled[0]
    np.testing.assert_allclose(near[settled], ends[settled], atol=1e-2 * size.max())
    share = bound[0] / size[0]
    short.at_ridge(ridges[0], rtol=1.1 * share)
    for limit in ({}, {"rtol": 0.9 * share}):
        with pytest.raises(RuntimeError, match="too few steps"):
            short.at_ridge(ridges[0], **limit)
    full.at_ridge(ridges[0])
    with pytest.raises(RuntimeError, match="too few steps"):
        full.at_ridge(-ridges[0])

    assert full.least_light < short.least_light < np.sum(field**2)
    np.testing.assert_allclose(
        full.least_light, np.linalg.lstsq(matrix, field)[1][0], rtol=1e-6
    )
    with pytest.raises(RuntimeError, match="see least_light"):
        short.for_light(0.9 * short.least_light)
    wanted = 1.5 * short.least_light
    with pytest.raises(RuntimeError, match="too few steps"):
        short.for_light(wanted)
    # The light is reached all the same, with a stroke that is at most so much larger.
    ridge = short.ridge_for(wanted)
    command = short.at_ridge(ridge, rtol=jnp.inf)
    np.testing.assert_allclose(np.sum((field + matrix @ command) ** 2), wanted)
    stroke, least = (jnp.linalg.norm(c) for c in (command, full.for_light(wanted)))
    assert least <= stroke
    assert stroke**2 - least**2 <= short.miss_nm(ridge) ** 2


@double
def test_a_field_that_is_dark_enough_needs_no_command():
    """Fails if an answer to no question is a number that is not finite."""
    matrix = jnp.asarray(np.random.default_rng(0).normal(size=(5, 3)))

    def path(field):
        return CommandPath.from_map(lambda c: matrix @ c, field, 3)

    field = jnp.arange(5.0)
    value, slope = jax.value_and_grad(lambda x: jnp.sum(path(field).for_light(x)))(31.0)
    assert value == slope == 0
    np.testing.assert_array_equal(path(field).for_light(31.0, rtol=jnp.inf), 0)
    np.testing.assert_array_equal(path(jnp.zeros(5)).for_light(0.0), 0)
    np.testing.assert_array_equal(path(jnp.zeros(5)).at_ridge(1.0), 0)
    with pytest.raises(RuntimeError, match="cannot be autodifferentiated"):
        jax.grad(lambda x: jnp.sum(path(x).at_ridge(1.0)))(field)


def test_unit_response_curvature():
    """Fails if inverting the light loses the curvature.

    One mode of unit response has command sqrt(light) - 1 and ridge
    sqrt(light) / (1 - sqrt(light)). Allow 32 roundings in the inverse.
    """
    path = CommandPath.from_map(lambda c: c, jnp.ones(1), 1)
    light = jnp.asarray(0.25)

    def command(y):
        return path.for_light(y)[0]

    found = [jax.hessian(command)(light), jax.hessian(path.ridge_for)(light)]
    np.testing.assert_allclose(found, [-2, 8], rtol=64 * jnp.finfo(light.dtype).eps)


def test_the_light_has_a_slope_without_a_ridge():
    """Fails if the slope of the light is lost at a ridge of zero, a legal one.

    A mode of unit response takes from a field of 2 and not from one of 3, so a ridge
    ``r`` leaves ``9 + 4 (r / (1 + r))**2``, with a slope of 0 and a curvature of 8.
    """
    path = CommandPath.from_map(
        lambda c: jnp.array([c[0], 0.0]), jnp.array([2.0, 3.0]), 1
    )
    slopes = jax.grad(path.light)(0.0), jax.hessian(path.light)(0.0)
    np.testing.assert_allclose(slopes, [0, 8], atol=1e-5)
    np.testing.assert_allclose(path.light(jnp.inf), 13, rtol=1e-6)


def test_single_precision_keeps_three_digits():
    """Fails if a small ridge loses its digits, as it does in normal equations.

    At a ridge of 1e-6 of the largest squared strength, normal equations in single
    precision are wrong by a tenth. The reference is an SVD in double precision.
    """
    rng = np.random.default_rng(0)
    turns = [np.linalg.qr(rng.normal(size=(n, 90)))[0] for n in (400, 90)]
    matrix = 120 * turns[0] * np.geomspace(1, 1e-5, 90) @ turns[1].T
    field = matrix @ rng.normal(size=90) + 1e-3 * rng.normal(size=400)
    left, sizes, right = np.linalg.svd(matrix, full_matrices=False)
    ridge = 1e-6 * sizes[0] ** 2
    wanted = -right.T @ (sizes / (sizes**2 + ridge) * (left.T @ field))
    single = jnp.asarray(matrix, jnp.float32)
    laid = CommandPath.from_map(
        lambda c: single @ c, jnp.asarray(field, jnp.float32), 90
    )
    assert laid.along_nm.dtype == jnp.float32
    error = np.linalg.norm(laid.at_ridge(ridge) - wanted) / np.linalg.norm(wanted)
    assert error < 1e-3


def _older(case):
    """Return the names, field, weights and last command of an older dig."""
    if case == "two_dm_oracle":
        path, light, mask = two_mirrors()
        weights = 1.0 * mask
    elif case == "weighted_oracle":
        path, light, mask = one_mirror(flaws=_ONE, wide=True)
        drawn = np.random.default_rng(0).uniform(0.1, 2.0, int(mask.sum()))
        weights = jnp.zeros(mask.shape).at[mask].set(drawn)
    else:
        path, light, mask = one_mirror()
        weights = 1.0 * mask
    if case == "broadband_oracle":
        light = _band(light, 0.05, 2)
        weights = 0.5 * weights
    stages = [stage.name for stage in path.stages if stage.name.startswith("dm")]
    return *path_field(path, stages, light), weights, OLDER[f"{case}_command"]


CASES = (
    "broadband_oracle",
    "two_dm_oracle",
    "weighted_oracle",
    "predictive",
    "strokemin",
)


@double
@pytest.mark.medium(reason="five optics, linearized twelve times each")
@pytest.mark.parametrize("case", CASES)
def test_no_older_command_was_better(case):
    """Fails if a law that this path replaced needed less stroke for its light.

    The stored commands are the ends of 4 to 6 steps of electric field conjugation, for
    two wavelengths, two mirrors and weighted pixels, of a law that extrapolates the
    field, and of stroke minimization with a grid of ridges. The light is that of the
    optic itself, not of its linear model. So the path is laid again about its command.
    """
    names, field, weights, older = _older(case)
    flat = jnp.zeros(len(names))

    @jax.jit
    def light(nm):
        return jnp.sum(weights * jnp.abs(field(nm)) ** 2)

    @jax.jit
    def again(nm, wanted):
        star = StarField.linearize(field, names, nm)
        # The field that the line gives a flat mirror, so the price is on the whole.
        whole = star.at(Wavefront(names, flat))
        return CommandPath.build(star, whole, names, weights).for_light(wanted)

    history, start = OLDER[f"{case}_history"], light(flat)
    norm = jnp.sum(weights) if case != "broadband_oracle" else 2 * jnp.sum(weights)
    np.testing.assert_allclose(start / norm, history[0], rtol=1e-9)
    wanted, nm = light(older), jnp.asarray(older)
    assert wanted < 1.001 * history[-1] * norm
    for _ in range(12):
        nm = again(nm, wanted)
    np.testing.assert_allclose(light(nm), wanted, rtol=1e-3)
    assert jnp.linalg.norm(nm) < 0.999 * np.linalg.norm(older)


@double
def test_two_mirrors_take_what_one_cannot():
    """Fails if the modes of the second mirror do not count.

    A mirror in the pupil cannot take a speckle away on both sides of the star, and the
    path says so before anyone digs. With three wavelengths two mirrors leave a part.
    """
    path, light, mask = two_mirrors()

    def least(stages, light):
        names, field = path_field(path, stages, light)
        star = StarField.linearize(field, names, jnp.zeros(len(names)))
        laid = CommandPath.build(star, star.field, names, mask)
        return laid.least_light / laid.light(jnp.inf)

    assert least(["dm1"], light) > 0.3
    assert least(["dm1", "dm2"], light) < 1e-6
    wide = _band(light, 0.075, 3)
    assert least(["dm1"], wide) > 0.8
    assert 1e-3 < least(["dm1", "dm2"], wide) < 0.6


@double
def test_one_arm_sees_the_drift_that_all_arms_lose():
    """Fails if an arm that does not sense steers the mirror, or a weight is squared.

    A drift in front of a beam splitter is seen in one arm. The path of that arm gives
    the opposite of the drift, which darkens the other arm too. Where two arms disagree
    the command is the weighted mean, and equal modes share it.
    """
    setup = wfs_plus_science(sci_ncpa_nm=0.0).params
    system, light, mask = setup["system"], setup["input_field"], setup["masks"]["wfs"]
    drift = jnp.array([0.4, -0.2, 0.3, 0.1])
    names = ("a", "b", "c", "d")

    def field(nm):
        out, _ = system.with_commands(trunk={"shared_dm": nm}).propagate(light)
        return jnp.stack([out["sci"].data, out["wfs"].data])

    star = StarField.linearize(field, names, jnp.zeros(4))
    moved = star.slope(drift)
    sensed = moved.at[0].set(1.0)  # nothing is known of the science arm
    weights = jnp.array([0.0, 1.0])[:, None, None] * mask
    command = CommandPath.build(star, sensed, names, weights).at_ridge(1e-12)
    np.testing.assert_allclose(command, -drift, rtol=1e-8)
    left = (moved + star.slope(command))[0] * mask
    assert np.abs(left).max() < 1e-7 * np.abs(moved[0] * mask).max()

    def two_arms(weights):
        root = jnp.sqrt(jnp.asarray(weights))
        arms = root * jnp.array([1.0, 4.0])
        return CommandPath.from_map(lambda c: root * c[0], arms, 1).at_ridge(0.0)

    np.testing.assert_allclose(two_arms([1.0, 2.0]), -3, rtol=1e-12)
    np.testing.assert_allclose(two_arms([0.0, 2.0]), -4, rtol=1e-12)
    twins = CommandPath.from_map(lambda c: c.sum()[None], jnp.array([2.0]), 2)
    np.testing.assert_allclose(twins.at_ridge(0.0), [-1.0, -1.0], rtol=1e-12)


@double
def test_a_command_for_a_drift_that_is_foreseen():
    """Fails if the command answers the drift that was, and not the one to come.

    A mode wanders smoothly, and it is known exactly in one frame. The law of the drift
    carries it to the next one, and the path takes the field away that this makes. The
    mirror can answer all of it, so what is left is the scatter of the forecast. Over
    20,000 drifts that is its variance to 2 percent. The command for the last field
    leaves over twice as much.
    """
    rng = np.random.default_rng(0)
    table = rng.normal(size=(4, 1, 6, 6)) + 1j * rng.normal(size=(4, 1, 6, 6))
    table[3] = 0.8 * table[0] - 0.5 * table[2]
    mirror, still = ("dm0", "dm1", "dm2"), jnp.zeros((1, 6, 6))
    star = StarField.from_table((*mirror, "ripple"), jnp.zeros(4), still, table)
    drift = Process(("ripple",), [0.3], [40.0], [6.0])
    flow, stir = drift.step(1.0)

    def frame(key):
        one, two = jax.random.split(key)
        now = drift.stationary().sample(one)
        after = flow @ now + stir @ jax.random.normal(two, (2,))

        def left(expected):
            field = star.at(Wavefront(("ripple",), expected[:1]))
            command = CommandPath.build(star, field, mirror).at_ridge(1e-9)
            seen = Wavefront((*mirror, "ripple"), jnp.append(command, after[0]))
            return jnp.sum(jnp.abs(star.at(seen)) ** 2)

        # What Process.advance does to the mean of a belief.
        return left(flow @ now), left(now)

    keys = jax.random.split(jax.random.key(0), 20_000)
    ahead, behind = jnp.mean(jnp.stack(jax.lax.map(frame, keys)), axis=1)
    alone = np.sum(np.abs(table[3]) ** 2)
    np.testing.assert_allclose(ahead, alone * jnp.sum(stir[0] ** 2), rtol=0.05)
    assert behind > 2 * ahead
