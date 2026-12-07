"""Tests for the correlated dual-channel speckle constructor and eps access."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from optixstuff import (
    NO_LINEAR_BOUND,
    OUT_OF_LINEAR_RANGE,
    FocalResponse,
    LinearRemainder,
)
from optixstuff.grids import Frame, PixelGrid
from physicaloptix import ChannelLinearization, MultiChannelLinearization

from tiptilt.speckle import TabulatedSpeckleField, correlated_channel_fields

EPOCH = Epoch()

NPIX, M_SHARED = 8, 3

# input_energy / pixel_scale_lod**2 = 1.0: unit flux-fraction normalization
# for every 0.25-lambda/D channel below.
_E_IN = 0.25**2


def _synthetic_mcl(key, names=("a", "b"), pixel_scales=None):
    """Hand-built two-channel linearization: random blocks, no propagation."""
    if pixel_scales is None:
        pixel_scales = {name: 0.25 for name in names}
    channels = []
    for name in names:
        key, key_e, key_g = jax.random.split(key, 3)
        e_nom = (
            jax.random.normal(key_e, (NPIX, NPIX))
            + 1j * jax.random.normal(key_e, (NPIX, NPIX))
        ) * 1e-5
        g = (
            jax.random.normal(key_g, (M_SHARED, NPIX, NPIX))
            + 1j * jax.random.normal(key_g, (M_SHARED, NPIX, NPIX))
        ) * 1e-3
        channels.append(
            ChannelLinearization(
                name=name,
                e_nom=e_nom,
                g_shared=g,
                grid=PixelGrid.focal(
                    NPIX, pixel_scales[name], Frame(500.0, 1.0, "circumscribed")
                ),
            )
        )
    return MultiChannelLinearization(
        channels=tuple(channels), wavelength_nm=500.0, kind="opd", input_energy=_E_IN
    )


def _white_psd(n=256):
    frequencies = jnp.linspace(1e-5, 1e-2, n)
    return frequencies, jnp.ones(n)


class TestCorrelatedChannelFields:
    @pytest.mark.parametrize(("kind", "ratio"), [("opd", 0.25), ("amplitude", 1.0)])
    def test_channel_halo_follows_shared_basis_kind(self, kind, ratio):
        """The squared shared and local mode sum gives the exact-algebra halo.

        Fails if the channel exports a wavelength law different from its basis.
        """
        mcl = _synthetic_mcl(jax.random.PRNGKey(0), names=("a",))
        channel = replace(mcl["a"], e_nom=jnp.zeros_like(mcl["a"].e_nom))
        mcl = replace(mcl, channels=(channel,), kind=kind)
        frequencies, psd = _white_psd(8)
        field = correlated_channel_fields(
            mcl,
            jnp.eye(M_SHARED),
            key=jax.random.PRNGKey(1),
            frequencies_hz=frequencies,
            psd=psd,
            local={"a": (channel.g_shared[:1], jnp.eye(1))},
            epoch=EPOCH,
        )["a"]
        blue, red = field.realize(wavelength_nm=jnp.array([500.0, 1000.0])).image.data
        np.testing.assert_allclose(red / blue, ratio, rtol=1e-12, atol=0)

    def test_channel_requires_known_kind_and_matching_covariances(self):
        """The shared and local block dimensions are exact (mutation).

        Fails if an unknown kind is accepted or a covariance supplies one
        coefficient for several sensitivity columns.
        """
        mcl = _synthetic_mcl(jax.random.PRNGKey(0), names=("a",))
        frequencies, psd = _white_psd(8)
        kwargs = dict(key=jax.random.PRNGKey(1), frequencies_hz=frequencies, psd=psd)
        with pytest.raises(ValueError, match="basis kind"):
            correlated_channel_fields(
                replace(mcl, kind=None),
                jnp.eye(M_SHARED),
                **kwargs,
                epoch=EPOCH,
            )
        with pytest.raises(ValueError, match=r"shared covariance.*\(1, 1\).*3 modes"):
            correlated_channel_fields(mcl, jnp.eye(1), **kwargs, epoch=EPOCH)
        with pytest.raises(ValueError, match=r"local covariance.*\(1, 1\).*2 modes"):
            correlated_channel_fields(
                mcl,
                jnp.eye(M_SHARED),
                local={"a": (mcl["a"].g_shared[:2], jnp.eye(1))},
                **kwargs,
                epoch=EPOCH,
            )

    def test_shared_draw_is_identical_across_channels(self):
        mcl = _synthetic_mcl(jax.random.PRNGKey(0))
        sigma = jnp.diag(jnp.asarray([4.0, 1.0, 0.25]))
        frequencies, psd = _white_psd()
        fields = correlated_channel_fields(
            mcl,
            sigma,
            key=jax.random.PRNGKey(1),
            frequencies_hz=frequencies,
            psd=psd,
            epoch=EPOCH,
        )
        assert set(fields) == {"a", "b"}
        np.testing.assert_array_equal(
            np.asarray(fields["a"].amplitudes), np.asarray(fields["b"].amplitudes)
        )
        np.testing.assert_array_equal(
            np.asarray(fields["a"].phases), np.asarray(fields["b"].phases)
        )

    def test_per_channel_normalization_and_blocks(self):
        mcl = _synthetic_mcl(jax.random.PRNGKey(0))
        sigma = jnp.eye(M_SHARED)
        frequencies, psd = _white_psd()
        fields = correlated_channel_fields(
            mcl,
            sigma,
            key=jax.random.PRNGKey(1),
            frequencies_hz=frequencies,
            psd=psd,
            epoch=EPOCH,
        )
        for name in ("a", "b"):
            assert float(fields[name].response.input_energy) == pytest.approx(
                mcl.input_energy
            )
            assert fields[name].grid == mcl[name].grid
            np.testing.assert_allclose(
                fields[name].response.per_pixel()[1],
                mcl[name].g_shared * np.sqrt(mcl[name].grid.pixel_area),
                rtol=4 * np.finfo(float).eps,
            )

    def test_cross_channel_field_covariance_matches_the_shared_block(self):
        """Time-averaged Cov(dE_a, dE_b) approaches G_a Sigma (G_b)^H."""
        mcl = _synthetic_mcl(jax.random.PRNGKey(0))
        sigma = jnp.diag(jnp.asarray([4.0, 1.0, 0.25]))
        frequencies, psd = _white_psd(512)
        fields = correlated_channel_fields(
            mcl,
            sigma,
            key=jax.random.PRNGKey(7),
            frequencies_hz=frequencies,
            psd=psd,
            epoch=EPOCH,
        )
        # Reconstruct the (shared) eps stream from the stored spectrum and
        # accumulate the empirical cross-channel field covariance.
        amp = jnp.asarray(fields["a"].amplitudes)  # (m, f)
        phase = jnp.asarray(fields["a"].phases)
        freqs = jnp.asarray(frequencies)
        times = jnp.linspace(0.0, 3.0 / float(freqs[0]), 4096)

        def eps_at(t):
            return jnp.sum(
                amp * jnp.cos(2 * jnp.pi * freqs[None, :] * t + phase), axis=1
            )

        eps = jax.vmap(eps_at)(times)  # (T, m)
        g_a = mcl["a"].g_shared.reshape(M_SHARED, -1)
        g_b = mcl["b"].g_shared.reshape(M_SHARED, -1)
        de_a = eps @ g_a  # (T, pix)
        de_b = eps @ g_b
        emp = (de_a.T.conj() @ de_b) / times.shape[0]  # E[dE_a* dE_b]
        target = (g_a.T.conj() * jnp.diag(sigma)) @ g_b
        rel = float(jnp.linalg.norm(emp - target) / jnp.linalg.norm(target))
        # Statistical agreement: one frozen realization scatters ~1/sqrt(N_eff).
        assert rel < 0.25

    def test_local_blocks_are_independent_across_channels(self):
        mcl = _synthetic_mcl(jax.random.PRNGKey(0))
        sigma = jnp.eye(M_SHARED)
        frequencies, psd = _white_psd()
        key_local = jax.random.PRNGKey(3)
        g_local = {
            name: (
                jax.random.normal(jax.random.fold_in(key_local, i), (2, NPIX, NPIX))
                + 0j
            )
            * 1e-3
            for i, name in enumerate(("a", "b"))
        }
        fields = correlated_channel_fields(
            mcl,
            sigma,
            key=jax.random.PRNGKey(1),
            frequencies_hz=frequencies,
            psd=psd,
            local={name: (g_local[name], 0.5 * jnp.eye(2)) for name in ("a", "b")},
            epoch=EPOCH,
        )
        # Shared rows identical; local rows differ (independent draws).
        amp_a = np.asarray(fields["a"].amplitudes)
        amp_b = np.asarray(fields["b"].amplitudes)
        np.testing.assert_array_equal(amp_a[:M_SHARED], amp_b[:M_SHARED])
        assert not np.allclose(amp_a[M_SHARED:], amp_b[M_SHARED:])
        assert fields["a"].response.G.shape[0] == M_SHARED + 2

    def test_channel_normalization_derives_from_shared_primitives(self):
        """Two channels with different plate scales get different derived
        normalizations from the ONE shared entrance energy -- the primitive
        crosses the seam, never a per-channel hand-fed scalar."""
        mcl = _synthetic_mcl(jax.random.PRNGKey(0), pixel_scales={"a": 0.25, "b": 0.5})
        frequencies, psd = _white_psd()
        fields = correlated_channel_fields(
            mcl,
            jnp.eye(M_SHARED),
            key=jax.random.PRNGKey(1),
            frequencies_hz=frequencies,
            psd=psd,
            epoch=EPOCH,
        )
        for name in ("a", "b"):
            field = fields[name]
            eps = field.coefficients(elapsed_s=0.0)
            de = jnp.einsum("m,myx->yx", eps, mcl[name].g_shared)
            parent = 2 * jnp.real(jnp.conj(mcl[name].e_nom) * de) + abs(de) ** 2
            parent *= mcl[name].grid.pixel_area / _E_IN
            np.testing.assert_allclose(
                field.realize(wavelength_nm=500.0).image.data,
                parent,
                rtol=1e-12,
                atol=1e-20,
            )

    def test_channel_fields_report_the_range_word_of_their_record(self):
        """Fails if a channel drops its remainder record or misreads the word.

        Channel ``a`` carries a bounded record and ``b`` none. With a tolerance
        far above the bound of the drawn displacements, ``a`` reports zero at
        the record's wavelength and the range bit elsewhere; with no tolerance
        it reports the range bit. ``b`` reports NO_LINEAR_BOUND with any
        tolerance, and so does a channel with local modes appended, which
        leaves the record's modes and so carries none. Exact.
        """
        mcl = _synthetic_mcl(jax.random.PRNGKey(0))
        record = LinearRemainder.from_basis(
            command_law="exponential",
            bounded=True,
            pure_phase=True,
            path_gain=1.0,
            field=jnp.ones(4),
            basis=jnp.ones((M_SHARED, 4)),
            scale=jnp.ones(M_SHARED),
            factor=1j,
            wavelength_domain_nm=(500.0, 500.0),
        )
        mcl = replace(mcl, channels=(replace(mcl["a"], remainder=record), mcl["b"]))
        frequencies, psd = _white_psd(8)
        options = dict(
            key=jax.random.PRNGKey(1), frequencies_hz=frequencies, psd=psd, epoch=EPOCH
        )
        wavelengths = jnp.array([500.0, 600.0])
        times = jnp.array([0.0, 30.0])

        def words(tolerance, local=None):
            fields = correlated_channel_fields(
                mcl, jnp.eye(M_SHARED), tolerance=tolerance, local=local, **options
            )
            return {
                name: field.realize(wavelength_nm=wavelengths, elapsed_s=times).status
                for name, field in fields.items()
            }

        out = OUT_OF_LINEAR_RANGE
        loose = words(1e6)
        np.testing.assert_array_equal(loose["a"], [[0, 0], [out, out]])
        np.testing.assert_array_equal(loose["b"], NO_LINEAR_BOUND)
        np.testing.assert_array_equal(words(None)["a"], out)
        local = {"a": (mcl["a"].g_shared[:1], jnp.eye(1))}
        np.testing.assert_array_equal(words(1e6, local)["a"], NO_LINEAR_BOUND)


class TestTabulatedEpsAccessor:
    def test_public_eps_interpolates_the_trajectory(self):
        times = jnp.asarray([0.0, 1.0, 2.0])
        table = jnp.asarray([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]])
        field = TabulatedSpeckleField(
            FocalResponse(
                jnp.zeros((4, 4), dtype=complex),
                jnp.zeros((2, 4, 4), dtype=complex),
                PixelGrid.regular(
                    (jnp.zeros((4, 4), dtype=complex)).shape,
                    0.25,
                    "lod",
                    frame=Frame(500.0, 1.0, "circumscribed"),
                ),
                _E_IN,
                500.0,
                wavelength_law="opd",
            ),
            times_s=times,
            eps_table=table,
            epoch=EPOCH,
        )
        np.testing.assert_allclose(
            np.asarray(field.coefficients(elapsed_s=0.5)),
            np.asarray([0.5, 1.0]),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(field.coefficients(elapsed_s=5.0)),
            np.asarray([2.0, 4.0]),
            atol=1e-12,
        )  # held at the endpoint


class TestOptixstuffConformance:
    def test_channel_fields_implement_the_speckle_contract(self):
        from optixstuff.speckle import AbstractSpeckleField

        mcl = _synthetic_mcl(jax.random.PRNGKey(0))
        frequencies, psd = _white_psd()
        fields = correlated_channel_fields(
            mcl,
            jnp.eye(M_SHARED),
            key=jax.random.PRNGKey(1),
            frequencies_hz=frequencies,
            psd=psd,
            epoch=EPOCH,
        )
        for field in fields.values():
            assert isinstance(field, AbstractSpeckleField)
            delta = field.realize(wavelength_nm=500.0, elapsed_s=30.0).image.data
            assert delta.shape == (NPIX, NPIX)
            assert bool(jnp.all(jnp.isfinite(delta)))
