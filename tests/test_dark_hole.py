"""A dark hole sensed and held on frames of the camera, with a planet in them."""

import os
import subprocess
import sys
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure, Frame, prepare
from coronagraphoto.night import star_field, take
from coronagraphoto.observation import COMPONENTS, collect
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import Shared, law, settled
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.files import difference, load, save
from hwoutils.status import INVALID_VARIANCE, NONFINITE, REJECTED
from optixstuff import FramePlan, Pointing
from optixstuff.grids import Frame as Lod
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Wavefront
from optixstuff.spectral import Band, Transmission
from optixstuff.star_field import StarField
from physicaloptix import (
    Field,
    Fraunhofer,
    ModeBasis,
    OpticalPath,
    PhaseScreen,
    PlaneKind,
    Stage,
    fourier_dm_basis,
)
from physicaloptix.elements import AngularMask, BandLimitedRoundMask, SampledOptic
from physicaloptix.live import LiveOptics
from physicaloptix.transforms import FullBandFraunhofer
from priorities import Gaussian, Process
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from tiptilt.dark_hole import DarkHoleLoop, conjugate, sense_field

pytestmark = pytest.mark.float64_only(reason="starlight at 1e-10 of the star")

BAND, D = Band(525.0, 575.0), 6.0
LOD = float(lambda_d_to_arcsec(1.0, BAND.low_nm, D))
PUPIL = PixelGrid.pupil(24)
MIRROR = fourier_dm_basis(PUPIL, n_actuators=12, k_min=3.0, k_max=6.0)
DM = tuple(f"dm{i}" for i in range(MIRROR.n_modes))
DRIFT = ("ripple", "swirl")
FRAME_S, GAP_S = 870.0, 30.0
STAR = 1e6  # photons/s/m^2/nm, a star of the fifth magnitude


def _optic(figure_nm):
    """A band-limited Lyot coronagraph with a mirror, two drifting modes and a flaw."""
    x, y = map(np.asarray, PUPIL.coordinates())
    r = np.hypot(x, y)
    entrance = Field(
        jax.nn.sigmoid(200 * (0.47 - r)) * (r < 0.5), PUPIL, PlaneKind.PUPIL
    )
    stop = SampledOptic(
        jax.nn.sigmoid(200 * (0.31 - r)) * (r < 0.5), PUPIL, PlaneKind.PUPIL
    )
    lens = FullBandFraunhofer(PUPIL, Lod(BAND.low_nm, D, "circumscribed"), 2)
    stages = (
        Stage("mask", AngularMask(BandLimitedRoundMask(25.0), lens)),
        Stage("stop", stop),
    )
    waves = [
        sum(np.cos(2 * np.pi * (a * x + b * y) + c) for a, b, c in modes)
        for modes in (
            ((3.4, 1.1, 0.3), (4.6, -1.7, 1.0), (4.1, 2.6, 2.0)),
            ((5.1, 0.4, 0.9), (3.7, -2.4, 2.2), (2.9, 3.1, 0.1)),
            ((4.3, 0.7, 1.4), (3.2, -1.2, 0.2), (3.9, 2.9, 2.7)),
        )
    ]
    maps = np.stack([wave / np.sqrt(np.mean(wave[r < 0.47] ** 2)) for wave in waves])
    names = (*DM, *DRIFT, "figure")
    own = jnp.zeros(len(names)).at[-1].set(figure_nm)
    modes = ModeBasis(jnp.concatenate([MIRROR.B, maps]), own, names=names)
    return LiveOptics(entrance, OpticalPath(stages), BAND, D, modes)


def _sky(planet):
    model = GridPhysicalModel(
        jnp.linspace(500, 600, 4),
        jnp.array([0.0, 90, 180]),
        jnp.full((1, 4, 3), planet),
        held="linear",
    )
    return Scene.from_classical(
        FlatStar(STAR, 0.0),
        Planet(jnp.ones(1), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.array([0.85]),
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        dust_free=True,
    )


def _observatory(
    optic, drift=None, pixel_lod=0.45, first=(10, 26), shape=(20, 9), array=40
):
    """The part of a detector where the hole is, from 2.7 to 6.3 lambda/D."""
    hardware = Hardware(
        shape=(array, array),
        pixel_scale_arcsec=pixel_lod * LOD,
        qe=0.9,
        dark_current_e_per_pixel_s=1e-4,
        read_noise_e_rms=0.5,
    )
    chip = IntegratingDetector(hardware, origin_yx=first, shape=shape)
    rule = BandRule.from_band(BAND, order=2)
    gain = Transmission([BAND.low_nm, BAND.high_nm], [0.3, 0.3])
    imager = Instrument(optic, "array", rule, gain)
    return Observatory(Telescope(25.0, drift), {"array": chip}, {"imager": imager})


def _visit(name, start_s, command=None):
    """An exposure that puts the planet, due north, on the +x axis."""
    return Exposure(
        name,
        target="a",
        instrument="imager",
        start_s=start_s,
        pointing=Pointing(90.0),
        plan=FramePlan(FRAME_S, 1),
        command=command,
    )


def _in_one(field):
    """Return the row that puts copies of nearly one field into one.

    Copies do not interfere, so a unitary matrix that mixes them changes no light.
    """
    turn, _, _ = jnp.linalg.svd(field.reshape(len(field), -1), full_matrices=False)
    return turn[:, 0].conj()


class Night(eqx.Module):
    """The truth: the camera on one night. The clock is the start of the next frame."""

    sky: dict
    observatory: Observatory
    key: jax.Array

    def __call__(self, clock_s, command, key):
        """Take one frame, with the wavefront at its mean in the window."""
        now = _visit("now", clock_s, command)
        frame, _ = take(
            self.sky, self.observatory, now, self.key, read_key=key, windows=1
        )
        return clock_s + FRAME_S + GAP_S, frame

    @property
    def path(self):
        """The history of the drift, by the rule of the simulator."""
        return self.observatory.telescope.drift.path(jax.random.split(self.key, 3)[0])


class World(eqx.Module):
    """A telescope whose mirror has dug a hole, and a loop that knows it."""

    night: Night
    ready: eqx.Module  # an exposure with the held command
    loop: DarkHoleLoop
    dithers_nm: jax.Array  # (S, 2, A)
    inside: jax.Array
    peak: jax.Array  # electrons per second of a planet as bright as the star


@pytest.fixture(scope="module")
def world():
    """Dig on the true field to about 4e-11 of the star, and form the held gain.

    The field comes from an exposure that holds the command, as in use.
    """
    drift = Process(DRIFT, jnp.full(2, 0.005), jnp.full(2, 2e4))
    observatory, sky = _observatory(_optic(0.3), drift), {"a": _sky(1e-10)}
    still = Wavefront(DM, jnp.zeros(len(DM)))
    ready = prepare(sky, observatory, _visit("one", 0.0, still))
    peak = collect(ready).charge.data[1].max() / 1e-10 / FRAME_S
    x, y = observatory.detectors["array"].grid.coordinates()
    r = jnp.hypot(x, y) / LOD
    inside = (r > 3.2) & (r < 5.8)
    names = DM + DRIFT

    @eqx.filter_jit
    def star_at(command):
        nm = jnp.concatenate([command, jnp.zeros(2)])
        one = eqx.tree_at(lambda r: r.command.mean_nm, ready, command)
        return StarField.linearize(star_field(one, names), names, nm)

    command, solve = jnp.zeros(len(DM)), eqx.filter_jit(conjugate)
    for _ in range(2):
        star = star_at(command)
        command = command + solve(star, star.field, DM, 3e-6 * peak, inside)
    star = star_at(command)
    answers = eqx.filter_jit(StarField.answers)(star, names)
    star = StarField.from_table(names, star.point_nm, star.field, answers)
    loop = DarkHoleLoop.build(
        star,
        drift,
        Wavefront(DM, command),
        1e-6 * peak,
        hole=inside,
        frame_s=FRAME_S,
        gap_s=GAP_S,
        noise_e2=0.4,
    )
    u = jnp.asarray(np.random.default_rng(0).normal(size=(12, len(DM))))
    light = jnp.abs(jnp.einsum("sa,acyx->scyx", u, answers[:-2])) ** 2
    level = light.sum(axis=1)[:, inside].mean(axis=1) / peak
    u = u * jnp.sqrt(1e-10 / level)[:, None]
    dithers_nm = jnp.stack([u, -u], axis=1)
    ready = eqx.tree_at(lambda r: r.command.mean_nm, ready, command)
    night = Night(sky, observatory, jax.random.key(0))
    return World(night, ready, loop, dithers_nm, inside, peak)


def test_the_loop_expects_the_light_of_its_command(world):
    """Fails if the command counts twice, in the exposure and in the coefficients.

    The star's field comes from an exposure that holds the command, and the loop asks
    for it at the command. Twice the command would undo the hole. The camera is given a
    drift of zero, or it adds the light of the scatter that it expects.
    """
    names = world.ready.telescope.drift.names
    still = Wavefront(names, jnp.zeros(len(names)))
    light = collect(world.ready, still).charge.data[0]
    field = world.loop.star.at(world.loop.held)
    expected = FRAME_S * jnp.sum(jnp.abs(field) ** 2, axis=0)
    miss = jnp.abs(expected - light)[world.inside]
    assert miss.max() < 0.05 * light[world.inside].mean()


def test_pairs_of_probes_give_the_classical_estimate():
    """Fails if a probe enters with a wrong sign, factor or phase.

    With opposite pairs and one variance for all frames of a pixel, the light that
    belongs to the pixel takes out the sums, and least squares on the differences are
    left. Repeating a single probe must leave both prior widths intact. With
    three probes that are no pairs, noiseless frames give the field back.
    """
    rng = np.random.default_rng(0)
    p = rng.normal(size=(2, 2, 3, 4)) + 1j * rng.normal(size=(2, 2, 3, 4))
    p = 30 * jnp.asarray(p[0])
    probes = jnp.stack([p[0], -p[0], p[1], -p[1]])
    data = jnp.asarray(rng.normal(2000.0, 40.0, size=(4, 3, 4)))
    variance = jnp.broadcast_to(jnp.asarray(rng.uniform(1, 2, (3, 4))), data.shape)
    star = StarField.from_table(
        (), jnp.zeros(0), jnp.zeros((1, 3, 4)), jnp.zeros((0, 1, 3, 4))
    )
    seconds = 100.0
    parts = data, 0, variance[0], probes / 10, 1e4
    found, _ = sense_field(star, *parts, frame_s=seconds, sensed_on=("a", "b"))
    # Two differences 4 Re(conj(field) p) for the two parts of the field of a pixel.
    rows = 4 * jnp.moveaxis(jnp.stack([p.real, p.imag], axis=-1), 0, 2)
    pairs = jnp.moveaxis(data[::2] - data[1::2], 0, -1)[..., None]
    parts = np.linalg.solve(rows, pairs)[..., 0]
    classic = parts[..., 0] + 1j * parts[..., 1]
    np.testing.assert_allclose(10 * found.field[0], classic, rtol=1e-5)
    assert found.sensed_on == ("a", "b")

    three = 40 * jnp.exp(2j * jnp.pi * jnp.arange(3) / 3)[:, None, None]
    three = jnp.broadcast_to(three, (3, 3, 4))
    field = p[0] / 10
    dust = jnp.arange(12.0).reshape(3, 4)
    seen = jnp.abs(field + three) ** 2 + dust
    # Without any change in the probe, background and field are indistinguishable.
    fixed = jnp.ones_like(three)
    unchanged, words = sense_field(
        star,
        101 * fixed.real,
        0,
        100 * fixed.real,
        fixed,
        1e4,
        frame_s=1.0,
        sensed_on=(),
    )
    np.testing.assert_array_equal(words, 0)
    np.testing.assert_allclose(unchanged.field, star.field, atol=1e-7)
    np.testing.assert_allclose(unchanged.error[0, 0, 0, 0], np.sqrt(2) * 1e4, rtol=1e-6)
    # One pixel is known before, another one has no valid variance. A third one has a
    # broken value in one of its frames, and then the others say nothing either.
    star = replace(star, field=jnp.full((1, 3, 4), 2.0 + 1j))
    sd = jnp.full((3, 4), 1e3).at[1, 1].set(1e-9)
    noise = jnp.ones((3, 4)).at[2, 2].set(0.0)
    parts = seen.at[1, 0, 3].set(jnp.inf), 0, noise, three, sd
    found, status = sense_field(star, *parts, frame_s=1.0, sensed_on=())
    wanted = field.at[jnp.array([1, 2, 0]), jnp.array([1, 2, 3])].set(2 + 1j)
    np.testing.assert_allclose(found.field[0], wanted, rtol=1e-5, atol=1e-7)
    for at in ((10, 0, 2, 2), (3, 0, 0, 3)):
        np.testing.assert_allclose(found.error[at], 1e3 * 2**0.5)
    refused = np.zeros((3, 4), int)
    refused[2, 2], refused[0, 3] = INVALID_VARIANCE, NONFINITE
    np.testing.assert_array_equal(status, refused)


@pytest.mark.medium(reason="the camera behind a finer detector, and 1000 estimates")
def test_a_sensed_field_errs_by_its_scatter():
    """Fails if the error that a sensed field states is not the one that it makes.

    1000 draws of two pairs of probes on frames of the camera, with a flaw of 0.1 nm
    that the model lacks and a planet at 1e-8 beside it. Pixels of 0.15 lambda/D, one
    field for each. The mean square of 144,000 errors over their stated size is 1 to
    0.004, and the rest is the field that varies over a pixel, a hundredth of it.
    """
    options = dict(pixel_lod=0.15, first=(40, 63), shape=(12, 12), array=80)
    true = _observatory(_optic(0.1), **options)
    sky = {"a": _sky(1e-8)}
    ready = prepare(sky, true, _visit("one", 0.0))
    believed = prepare(sky, _observatory(_optic(0.0), **options), _visit("one", 0.0))
    u = jnp.asarray(np.random.default_rng(1).normal(size=(2, len(DM)))) * 0.03
    commands = jnp.stack([u[0], -u[0], u[1], -u[1]])

    @eqx.filter_jit
    def frames(ready, believed):
        def charge(command):
            light = collect(ready, Wavefront(DM, command)).charge
            return light.weigh("component", jnp.ones(len(COMPONENTS))).data

        still, clean = jnp.zeros(len(DM)), star_field(believed, DM)
        # Two wavelengths and four places in a pixel have nearly one field.
        bent = jax.lax.map(clean, commands) - clean(still)
        turn = _in_one(bent[0])
        probes = jnp.einsum("c,kcyx->kyx", turn, bent)
        field = jnp.tensordot(turn, star_field(ready, DM)(still), 1)
        design = jnp.tensordot(turn, clean(still), 1)
        return jax.vmap(charge)(commands), probes, field, design

    charge, probes, field, design = frames(ready, believed)
    star = StarField.from_table(
        (), jnp.zeros(0), design[None], jnp.zeros((0, 1, 12, 12))
    )
    chip, plan = ready.detector, ready.plan
    variance = jnp.stack([chip.variance(charge[i], plan) for i in range(4)])

    @eqx.filter_jit
    def trial(key):
        keys = jax.random.split(key, 4)
        data = jax.vmap(lambda k, q: chip.draw(k, q, plan))(keys, charge)
        parts = data, 0, variance, probes, 1e3
        found, _ = sense_field(star, *parts, frame_s=FRAME_S, sensed_on=("now",))
        sd = jnp.linalg.norm(found.error, axis=0)
        return (found.field[0] - field) / sd[0], sd[0]

    z, sd = jax.lax.map(trial, jax.random.split(jax.random.key(0), 1000))
    assert 3 < jnp.median(jnp.abs(field) / sd[0])
    np.testing.assert_allclose(jnp.mean(jnp.abs(z) ** 2), 1, atol=0.02)
    assert jnp.sqrt(jnp.mean(jnp.abs(jnp.mean(z, axis=0)) ** 2)) < 0.1


def test_the_command_is_the_dense_solution():
    """Fails if a product is not the transpose of the other, or a weight is lost."""
    rng = np.random.default_rng(0)
    table = rng.normal(size=(6, 2, 3, 4)) + 1j * rng.normal(size=(6, 2, 3, 4))
    field = rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))
    weights = rng.uniform(size=(3, 4)) * (rng.uniform(size=(3, 4)) > 0.3)
    names = tuple("abcdef")
    star = StarField.from_table(names, jnp.zeros(6), field, table)
    found = conjugate(star, star.field, ("e", "b", "a"), 0.7, weights, rtol=1e-12)
    rows = (table[[4, 1, 0]] * np.sqrt(weights)).reshape(3, -1)
    rows = np.concatenate([rows.real, rows.imag], axis=1)
    wanted = (field * np.sqrt(weights)).ravel()
    wanted = np.concatenate([wanted.real, wanted.imag])
    dense = np.linalg.solve(rows @ rows.T + 0.7 * np.eye(3), -rows @ wanted)
    np.testing.assert_allclose(found, dense, rtol=1e-9)
    with pytest.raises(ValueError, match="does not answer"):
        conjugate(star, star.field, ("e", "z"), 0.7)


def _dense_pairwise_dig(truth, model, probes, ridge, steps):
    """Return the command of pairwise probing and field conjugation, written out.

    The difference of the frames of a probe and its opposite is
    ``4 Re(conj(field) p)``, with ``p`` half of the difference of the model's two
    fields. Two or more probes give the field of each pixel by least squares. The
    command then solves ``(Re(G^H G) + ridge) c = -Re(G^H field)``, with ``G`` the
    model's derivative about a flat mirror.
    """
    flat = jnp.zeros(len(DM))
    g = np.asarray(jax.jacfwd(model)(flat)).reshape(-1, len(DM))
    price = ridge * np.eye(len(DM))
    command = np.zeros(len(DM))
    for _ in range(steps):
        p = np.stack([model(command + s) - model(command - s) for s in probes]) / 2
        light = [np.abs(truth(command + s)) ** 2 for s in probes]
        other = [np.abs(truth(command - s)) ** 2 for s in probes]
        diff = np.stack(light) - np.stack(other)
        p, diff = p.reshape(len(probes), -1), diff.reshape(len(probes), -1)
        rows = 4 * np.stack([p.real, p.imag], axis=-1)
        re, im = np.array(
            [np.linalg.lstsq(rows[:, k], diff[:, k])[0] for k in range(p.shape[1])]
        ).T
        command = command - np.linalg.solve(
            (g.conj().T @ g).real + price, (g.conj().T @ (re + 1j * im)).real
        )
    return command


@pytest.mark.medium(reason="the camera for each of its frames")
def test_digging_gives_what_a_dense_loop_gives():
    """Fails if a loop on frames digs another hole than the dense one written here.

    A star alone, no noise, four pairs of probes, a flaw of 0.3 nm that neither loop
    knows, three steps. On frames that are the squared field at points of the focal
    plane the commands agree to what the square of a probe leaves. The camera
    integrates over pixels of 0.2 lambda/D, which is a percent of the light.
    """
    nm = 550.0
    optic, clean = _optic(0.3), _optic(0.0)
    focal = PixelGrid.focal(40, 0.2, Lod(nm, D, "circumscribed"))
    window = np.s_[10:30, 34:40]

    def field_at_points(optic):
        """The field at the points of the window as a function of the command."""
        mirror = Stage("dm", PhaseScreen(MIRROR, PUPIL, wavelength_nm=nm))
        science = Stage("science", Fraunhofer(PUPIL, focal))
        stages = optic.path.at_wavelength(nm).stages
        path = OpticalPath((mirror, *stages, science))
        phase = 2j * jnp.pi * optic.modes.opd() / nm
        light = eqx.tree_at(
            lambda f: f.data, optic.entrance, optic.entrance.data * jnp.exp(phase)
        )

        @jax.jit
        def field(command):
            screen = path.stages[0].op.with_command(command)
            moved = eqx.tree_at(lambda p: p.stages[0].op, path, screen)
            return moved.propagate(light)[0].data[window]

        return field

    truth, model = field_at_points(optic), field_at_points(clean)
    flat = jnp.zeros(len(DM))
    u = np.random.default_rng(0).normal(size=(4, len(DM))) * 0.02
    g = jax.jacfwd(model)(flat).reshape(-1, len(DM))
    # The ridge is a part of the largest curvature.
    ridge = 1e-3 * float(jnp.linalg.eigvalsh((g.conj().T @ g).real)[-1])
    command = _dense_pairwise_dig(truth, model, u, ridge, 3)

    @eqx.filter_jit
    def dig(command, frame_of, field_of, ridge):
        star = StarField.linearize(field_of, DM, jnp.zeros(len(DM)))
        steps = jnp.concatenate([u, -u])
        # Half of a difference is free of the square.
        probes = [(field_of(command + s) - field_of(command - s))[0] / 2 for s in steps]
        data = jnp.stack([frame_of(command + s) for s in steps])
        ones = jnp.ones(data.shape)
        parts = data, 0, ones, jnp.stack(probes), 1e3 * data.max() ** 0.5
        found, _ = sense_field(star, *parts, frame_s=1.0, sensed_on=())
        return command + conjugate(star, found.field, DM, ridge, rtol=1e-12)

    scale = 1e12  # the light of the optic has no unit

    def point_frame(c):
        return scale * jnp.abs(truth(c)) ** 2

    def point_field(c):
        return jnp.sqrt(scale) * model(c)[None]

    mine = flat
    for _ in range(3):
        mine = dig(mine, point_frame, point_field, scale * ridge)
    np.testing.assert_allclose(mine, command, atol=1e-5 * np.abs(command).max())

    pixel_lod = 0.2 * nm / BAND.low_nm
    options = dict(pixel_lod=pixel_lod, first=(10, 34), shape=(20, 6))
    ready = prepare({"a": _sky(0.0)}, _observatory(optic, **options), _visit("a", 0.0))
    rule = BandRule.from_band(BAND, order=1)
    ready = eqx.tree_at(lambda r: r.instrument.rule, ready, rule)
    believed = eqx.tree_at(lambda r: r.instrument.optics, ready, clean)
    copies = star_field(believed, DM)
    turn = _in_one(copies(mine))

    def field_of(nm):
        return jnp.tensordot(turn, copies(nm), 1)[None]

    unit = jnp.sum(jnp.abs(field_of(mine)) ** 2) / jnp.sum(jnp.abs(model(mine)) ** 2)

    def camera_frame(c):
        return collect(ready, Wavefront(DM, c)).charge.data.sum(axis=0) / FRAME_S

    seen = flat
    for _ in range(3):
        seen = dig(seen, camera_frame, field_of, unit * ridge)
    np.testing.assert_allclose(seen, command, atol=0.02 * np.abs(command).max())
    left = [jnp.mean(jnp.abs(truth(c)) ** 2) for c in (flat, command, seen)]
    assert left[1] < 1e-2 * left[0]
    np.testing.assert_allclose(left[2], left[1], rtol=0.1)


def floor_by_hand(still, slope, added, sigma, tau_s, frame_s, gap_s, other_e):
    """Starlight per pixel that no loop on these pairs can avoid, in electrons.

    A Kalman filter in plain matrices. The mean of a mode in a window is that of ten
    instants, whose covariance is written out. The difference of two frames holds all
    that a pair says, because each pixel has light of its own.

    Args:
        still: Field at the held command, ``(C, P)``.
        slope: Its change per nm of each drifting mode, ``(M, C, P)``.
        added: Field of the dithers, ``(S, 2, C, P)``.
        sigma: Width of each mode in nm.
        tau_s: Memory of each mode.
        frame_s: Length of a frame.
        gap_s: Time in front of each frame.
        other_e: Variance of a pixel that is not from the star.
    """
    count, step_s = len(sigma), frame_s + gap_s
    inside_s = gap_s + frame_s * (np.arange(10) + 0.5) / 10
    times = np.concatenate([inside_s, inside_s + step_s, [2 * step_s]])
    average = np.zeros((3, 21))  # two windows and the end
    average[0, :10] = average[1, 10:20] = 0.1
    average[2, 20] = 1
    lag = np.exp(-np.abs(times[:, None] - times) / tau_s[:, None, None])
    decay = np.exp(-times / tau_s[:, None])
    fresh = sigma[:, None, None] ** 2 * (lag - decay[:, :, None] * decay[:, None])
    fresh = np.einsum("mij,ai,bj->mab", fresh, average, average)
    left = decay @ average.T

    belief, floor = np.diag(sigma**2), []
    for step in range(3 * len(added)):
        probe = added[step % len(added)]
        joint = np.einsum("ma,mn,nb->ambn", left, belief, left)
        joint[:, range(count), :, range(count)] += fresh
        light = np.sum(np.abs(still + probe) ** 2, axis=1)
        for k in range(2):
            one = joint[k, :, k]
            light[k] += np.einsum("mcp,mn,ncp->p", slope.conj(), one, slope).real
        floor.append(light.mean())
        up, down = (
            2 * np.einsum("cp,mcp->pm", (still + p).conj(), slope).real for p in probe
        )
        rows = np.concatenate([up, -down, np.zeros_like(up)], axis=1)
        rows = rows / np.sqrt(light.sum(axis=0) + 2 * other_e)[:, None]
        joint = joint.reshape(3 * count, 3 * count)
        after = np.linalg.inv(np.linalg.inv(joint) + rows.T @ rows)
        belief = after[-count:, -count:]
    return np.mean(floor[len(added) :])


@pytest.mark.medium(reason="24 nights of 24 frames through the camera")
def test_a_held_hole_stays_at_its_floor(world):
    """Fails if the loop holds worse than photons and drift allow, or misjudges itself.

    24 histories of the drift, 12 pairs of frames each, with a planet at 1e-10. The
    floor is a filter written out by hand: static light, dithers, and what the drift
    does before it is seen. The light of the second half agrees with it within 10
    percent, and the errors of the loop with what it believes. Without a loop the hole
    is several times brighter. A pixel that the record rejects holds a NaN.
    """
    loop, drift = world.loop, world.loop.drift
    starts_s = (FRAME_S + GAP_S) * jnp.arange(24)

    class Spotted(eqx.Module):
        night: Night

        def __call__(self, clock_s, command, key):
            clock_s, frame = self.night(clock_s, command, key)
            data = frame.data.at[9, 4].set(jnp.nan)
            words = frame.status.at[9, 4].set(REJECTED)
            return clock_s, Frame(frame.exposure, data, words)

    def starlight(nm):
        light = FRAME_S * jnp.sum(jnp.abs(loop.star.at(nm)) ** 2, axis=0)
        return light[world.inside].mean()

    @eqx.filter_jit
    def night(world, key):
        one, two = jax.random.split(key)
        night = eqx.tree_at(lambda n: n.key, world.night, one)
        start, stationary = jnp.zeros(()), drift.stationary()
        _, _, held = loop.hold(
            Spotted(night), start, stationary, world.dithers_nm, two, first_gap_s=0.0
        )
        path = night.path
        truth = jax.vmap(path.window)(starts_s, starts_s + FRAME_S)
        sd = jnp.linalg.norm(held.root_nm, axis=-1).reshape(24, 2)
        z = (held.drift_nm.reshape(24, 2) - truth) / sd

        def lights(command, nm):
            moved = Wavefront(DRIFT, nm)
            left = starlight(Wavefront(DM, command) + moved)
            return left, starlight(loop.held + moved)

        light = jax.vmap(lights)(held.command_nm.reshape(24, -1), truth)
        return z, light, held.status

    keys = jax.random.split(jax.random.key(0), 24)
    z, (left, open_loop), status = jax.lax.map(lambda k: night(world, k), keys)
    assert not np.any(status)
    inside = np.asarray(world.inside)
    root = np.sqrt(FRAME_S)
    table = root * np.asarray(loop.star.answers(DM + DRIFT))[..., inside]
    floor = floor_by_hand(
        root * np.asarray(loop.star.field)[:, inside],
        table[-2:],
        np.einsum("ska,acp->skcp", world.dithers_nm, table[:-2]),
        np.asarray(drift.sigma),
        np.asarray(drift.tau_s),
        FRAME_S,
        GAP_S,
        0.4,
    )
    np.testing.assert_allclose(left[:, 12:].mean(), floor, rtol=0.1)
    assert open_loop[:, 12:].mean() > 2 * floor
    np.testing.assert_allclose(jnp.mean(z**2), 1, atol=0.25)


@pytest.mark.medium(reason="one step of the loop, forward and back")
def test_a_step_has_derivatives(world):
    """Fails if a step cuts a derivative in the drift, the ridge or the dither.

    The starlight after one step on noiseless light of the loop's own field, against
    central differences.
    """
    star, truth = world.loop.star, jnp.array([0.003, -0.005])

    def seen(clock_s, command, key):
        field = star.at(command + Wavefront(DRIFT, truth))
        light = FRAME_S * jnp.sum(jnp.abs(field) ** 2, axis=0)
        return clock_s, Frame("now", light + 1.0, jnp.zeros(light.shape, int))

    @eqx.filter_jit
    def left(logs):
        wide, ridge, dither = jnp.exp(logs)
        drift = Process(DRIFT, wide * world.loop.drift.sigma, world.loop.drift.tau_s)
        loop = DarkHoleLoop.build(
            star,
            drift,
            world.loop.held,
            ridge * 1e-4 * world.peak,
            hole=world.inside,
            frame_s=FRAME_S,
            gap_s=GAP_S,
            noise_e2=0.4,
        )
        _, belief, _ = loop.hold(
            seen,
            0.0,
            drift.stationary(),
            dither * world.dithers_nm[:1],
            jax.random.key(0),
            first_gap_s=GAP_S,
        )
        command = Wavefront(DM, loop.held.mean_nm + loop.gain @ belief.mean)
        field = star.at(command + Wavefront(DRIFT, truth))
        return jnp.sum(jnp.abs(field) ** 2 * world.inside)

    slope = eqx.filter_jit(jax.grad(left))(jnp.zeros(3))
    steps = 1e-4 * jnp.eye(3)
    wanted = [(left(step) - left(-step)) / 2e-4 for step in steps]
    np.testing.assert_allclose(slope, wanted, rtol=1e-4)
    assert np.all(np.abs(slope) > 1e-3 * left(jnp.zeros(3)))


_STEP_OF_A_FILE = """
import sys
import jax.numpy as jnp
from hwoutils.files import load, save
loop, ahead, commands, data = load(sys.argv[1])
words = jnp.zeros(data.shape, int)
read = loop.star.at(loop.held), loop.sense(ahead, commands, data, words)
save(sys.argv[2], (loop, read))
"""


@pytest.mark.medium(reason="starts a second interpreter")
def test_a_file_holds_the_loop(world, tmp_path):
    """Fails if a loop cannot be written, or another process reads another one.

    Its star's field is laid on the camera, not taken from a table. The other process
    has to make the same field and believe the same after one step.
    """
    names = DM + DRIFT
    nm = jnp.zeros(len(names))
    star = StarField.linearize(star_field(world.ready, names), names, nm)
    loop = replace(world.loop, star=star)
    belief = loop.drift.stationary().select(loop.drift.states)
    ahead = loop.predict(belief, [GAP_S, GAP_S])
    commands = loop.control(ahead, world.dithers_nm[0])
    data = jnp.full((2, *loop.hole.shape), 5.0)
    save(tmp_path / "loop.fit", (loop, ahead, commands, data))
    x64 = str(int(jax.config.jax_enable_x64))
    subprocess.run(
        [sys.executable, "-c", _STEP_OF_A_FILE, "loop.fit", "read.fit"],
        cwd=tmp_path,
        env=os.environ | {"JAX_ENABLE_X64": x64},
        check=True,
        timeout=300,
    )
    other, read = load(tmp_path / "read.fit")
    assert difference(loop, other) is None
    words = jnp.zeros(data.shape, int)
    here = loop.star.at(loop.held), loop.sense(ahead, commands, data, words)
    assert difference(read, here) is None


def _small(tau_s=2e4, settle_s=None):
    """A loop on 6 x 6 pixels with three mirror modes, one drift and no camera."""
    rng = np.random.default_rng(0)
    parts = rng.normal(size=(2, 4, 1, 6, 6))
    table = 30.0 * (parts[0] + 1j * parts[1])
    ripple = 0.8 * table[:1] - 0.5 * table[2:3]
    names = ("dm0", "dm1", "dm2", "ripple")
    table = jnp.concatenate([jnp.asarray(table[:3]), jnp.asarray(ripple)])
    star = StarField.from_table(names, jnp.zeros(4), table[3] / 450, table)
    hole = jnp.ones((6, 6), bool).at[0].set(False)
    return DarkHoleLoop.build(
        star,
        Process(("ripple",), [0.02], [tau_s], settle_s),
        Wavefront(names[:3], jnp.zeros(3)),
        1.0,
        hole=hole,
        frame_s=FRAME_S,
        gap_s=GAP_S,
        noise_e2=5.0,
    )


def test_a_step_is_the_filter_by_hand():
    """Fails if a step weighs its frames by another noise than that of their light.

    The noise is that of the expected light, of the drift that is not known and of the
    other electrons. The light that both frames share takes their sum, so the
    difference of the frames of each pixel is left. Three passes, each about the last.
    """
    loop, rng = _small(), np.random.default_rng(0)
    ahead = loop.predict(loop.drift.stationary(), [GAP_S, GAP_S])
    commands = loop.control(ahead, 0.01 * rng.normal(size=(2, 3)))
    data = rng.normal(900.0, 30.0, (2, 6, 6))
    words = jnp.zeros((2, 6, 6), int)
    found, why = eqx.filter_jit(DarkHoleLoop.sense)(loop, ahead, commands, data, words)
    assert why == 0

    windows = ["0:ripple", "1:ripple"]
    prior, inside = ahead.select(windows), np.asarray(loop.hole)
    root = np.sqrt(FRAME_S)
    answers = root * np.asarray(loop.star.answers(loop.star.names))[:, 0][:, inside]
    still = root * np.asarray(loop.star.field)[0][inside] + commands @ answers[:3]
    start, cov = np.asarray(prior.mean), np.asarray(prior.root @ prior.root.T)
    price, mean = np.linalg.inv(cov), start
    for _ in range(3):
        field = still + mean[:, None] * answers[3]
        slope = 2 * (field.conj() * answers[3]).real
        noise = np.abs(field) ** 2 + np.outer(np.diag(cov), np.abs(answers[3]) ** 2)
        line = np.abs(field) ** 2 - slope * mean[:, None]
        rows, weight = np.stack([slope[0], -slope[1]]), 1 / np.sum(noise + 5.0, axis=0)
        seen = np.subtract(*(data[:, inside] - line))
        cov = np.linalg.inv(price + weight * rows @ rows.T)
        mean = cov @ (price @ start + rows @ (weight * seen))
    after = found.select(windows)
    np.testing.assert_allclose(after.mean, mean, rtol=1e-6)
    np.testing.assert_allclose(after.root @ after.root.T, cov, rtol=1e-6)


def test_a_refused_step_keeps_the_prediction():
    """Fails if a step without a use changes a belief, a derivative or a gap.

    A slew kicks a mode that forgets in a minute, and the first frame starts at once.
    The frames hold a value that is not finite, and their status does not say so. The
    belief is then what the drift alone makes of the kick, in value and in slope.
    """
    loop = _small(tau_s=60.0)

    class Record(eqx.Module):
        data: jax.Array
        status: jax.Array

    def broken(clock_s, command, key):
        data = jnp.ones((6, 6)).at[2, 2].set(jnp.nan)
        return clock_s, Record(data, jnp.zeros((6, 6), int))

    @eqx.filter_jit
    @eqx.filter_value_and_grad(has_aux=True)
    def believed(kick_nm):
        still = Gaussian(("ripple",), jnp.zeros(1), 1e-3 * jnp.eye(1))
        waited = loop.drift.advance(still, 40.0, 0.0, "slew")
        kick = Gaussian(("ripple",), kick_nm[None], 1e-3 * jnp.eye(1))
        kicked = loop.drift.kick(waited, kick)
        night = broken, 0.0, kicked, jnp.zeros((2, 2, 3)), jax.random.key(0)
        _, _, held = loop.hold(*night, first_gap_s=0.0)
        return held.drift_nm[0, 0, 0], held.status

    (found, status), slope = believed(jnp.array(0.1))
    window, _ = loop.drift.coast(jnp.array([0.1]), FRAME_S)
    np.testing.assert_allclose(found, window[0], rtol=1e-12)
    np.testing.assert_allclose(slope, window[0] / 0.1, rtol=1e-12)
    np.testing.assert_array_equal(status, NONFINITE)


def test_a_loop_holds_the_states_of_a_smooth_drift():
    """Fails if the mirror is commanded from a lead of the drive, or a lead is dropped.

    What the loop hands on about its windows keeps each window's own mean and widths,
    and each step begins after its own gap: a long one before the first. With a settling
    time far below a frame the mode follows at once, and the loop has to do what it does
    without one. It holds the leads all the same.
    """

    def look(clock_s, command, key):
        data = 40.0 + jax.random.normal(key, (6, 6))
        return clock_s, Frame("seen", data, jnp.zeros((6, 6), int))

    def held(settle_s):
        loop = _small(settle_s=settle_s)
        dithers = 0.01 * jax.random.normal(jax.random.key(0), (2, 4, 3))
        start = look, 0.0, loop.drift.stationary()
        _, belief, night = loop.hold(
            *start, dithers, jax.random.key(1), first_gap_s=5000.0
        )
        return belief, night

    (rough, plain), (smooth, led) = held(None), held([1e-6])
    loop, sense = _small(), eqx.filter_jit(DarkHoleLoop.sense)
    known, gaps_s = loop.drift.stationary(), [5000.0, *[GAP_S] * 7]
    for step in range(2):
        ahead = loop.predict(known, gaps_s[4 * step : 4 * step + 4])
        data, words = plain.frames.data[step], plain.frames.status[step]
        after, _ = sense(loop, ahead, plain.command_nm[step], data, words)
        known = after.select(loop.drift.states)
    np.testing.assert_allclose(known.mean, rough.mean, rtol=1e-9)
    assert led.states == smooth.names == ("ripple", "ripple:lead")
    about, roots = led.about("abcdefgh"), led.root_nm.reshape(8, 2, -1)
    assert about.names[1] == "a:ripple:lead"
    np.testing.assert_array_equal(about.mean, led.drift_nm.ravel())
    for k, root in enumerate(roots):
        window = about.select([f"{'abcdefgh'[k]}:{state}" for state in led.states]).root
        np.testing.assert_allclose(window @ window.T, root @ root.T, atol=1e-15)
    np.testing.assert_allclose(led.command_nm, plain.command_nm, rtol=1e-6)
    np.testing.assert_allclose(led.drift_nm[..., 0], plain.drift_nm[..., 0], rtol=1e-6)
    np.testing.assert_allclose(smooth.mean[:1], rough.mean, rtol=1e-6)


def _two_colors(star, names):
    """Return the field of a star, and its answers, at two wavelengths alike."""
    return jnp.repeat(star.field, 2, 0), jnp.repeat(star.answers(names), 2, 1)


def test_what_a_loop_refuses():
    """Fails if a request that has no answer gets one."""
    loop = _small()
    star, mirror = loop.star, loop.held.names

    def hold(dithers_nm):
        start = lambda *now: now, 0.0, loop.drift.stationary()
        loop.hold(*start, dithers_nm, jax.random.key(0), first_gap_s=0.0)

    with pytest.raises(ValueError, match="two frames or more"):
        hold(jnp.zeros((3, 1, 3)))
    with pytest.raises(ValueError, match="expected a gain"):
        replace(loop, held=Wavefront(("dm0",), [0.0]))
    with pytest.raises(ValueError, match="a known command"):
        replace(loop, held=Wavefront(mirror, jnp.zeros(3), jnp.eye(3)))
    with pytest.raises(ValueError, match="repeat"):
        conjugate(star, star.field, ("dm0", "dm0"), 1.0)
    with pytest.raises(RuntimeError, match="ridge has to be positive"):
        conjugate(star, star.field, mirror, 0.0, loop.hole)
    with pytest.raises(RuntimeError, match="no weight may be negative"):
        conjugate(star, star.field, mirror, 2.0, -1.0)
    conjugate(star, star.field, mirror, 0.0)
    with pytest.raises(ValueError, match="a step needs one pass"):
        replace(loop, passes=0)
    colors = StarField.from_table(mirror, jnp.zeros(3), *_two_colors(star, mirror))
    frames = jnp.ones((3, 6, 6))
    with pytest.raises(ValueError, match="finds one field in each pixel"):
        sense_field(colors, frames, 0, 1.0, 1j * frames, 1.0, frame_s=1, sensed_on=())


@pytest.mark.medium(reason="the law of eight exposures, expanded three times")
def test_a_fit_starts_where_the_loop_was(world):
    """Fails if the loop does not hand on what the law of its frames needs.

    Eight exposures of a night with a drift of 1.5 to 2.8 widths. The law of a visit is
    a line, and laying it again about what it found last, without the width, finds its
    place. If the first line lies where the loop believed the drift, the second one
    gives the planet, to a hundredth of its error. If the first lies at no drift, the
    law takes the light of the commands for starlight that nothing cancels, and the
    second one is still off by five errors.
    """
    night = eqx.tree_at(lambda n: n.key, world.night, jax.random.key(23))
    dithers_nm, start = world.dithers_nm[:4], jnp.zeros(())
    stationary = world.loop.drift.stationary()
    _, _, held = world.loop.hold(
        night, start, stationary, dithers_nm, jax.random.key(0), first_gap_s=0.0
    )
    commands = held.command_nm.reshape(8, -1)
    exposures = [
        _visit(f"e{i}", 900.0 * i, Wavefront(DM, commands[i])) for i in range(8)
    ]
    names = [one.identity for one in exposures]
    windows = [f"{name}:{mode}" for name in names for mode in DRIFT]
    records = held.frames.data, held.frames.status
    data, words = (x.reshape(8, 20, 9) for x in records)
    frames = [Frame(*one) for one in zip(names, data, words, strict=True)]
    planet = Shared("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 30.0)
    sky, observatory = night.sky, night.observatory
    state = settled(sky, observatory, (planet,))

    def fit(about):
        joint = law(sky, observatory, exposures, state, about=about)
        found = joint.given(frames)[0].belief
        error = jnp.linalg.norm(found.root[0])
        there = found.select(windows)
        return found.mean[0], error, Gaussian(windows, there.mean, 0 * there.root)

    blind = fit(fit(None)[2])
    known = fit(fit(held.about(names))[2])
    last, error, _ = fit(known[2])
    assert abs(known[0] - last) < 0.05 * error
    assert abs(blind[0] - last) > 2 * error
