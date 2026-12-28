"""Tests for the hwo_sim reader, on synthetic files."""

import numpy as np
import pytest
from astropy.io import fits
from hwoutils.numerics import roundoff, sum_roundoff
from optixstuff.grids import Frame

from tiptilt.hwo_sim import load_hwo_sim, segment_zernike_series

NUM_WL, NUM_SEG, NUM_ZERN = 3, 2, 4
WAVELENGTHS_NM = np.array([500.0, 550.0, 600.0])
PIXEL_SCALE = 0.25


@pytest.fixture
def grid():
    """A 5x6 grid whose dark zone is an irregular subset of pixels."""
    rng = np.random.default_rng(1)
    dark_zone = rng.random((5, 6)) > 0.4
    return dark_zone, int(dark_zone.sum())


@pytest.fixture
def delivery_dir(tmp_path, grid):
    """Write a synthetic hwo_sim directory and return it with its arrays."""
    dark_zone, num_pix = grid
    rng = np.random.default_rng(2)
    e0 = rng.standard_normal((NUM_WL, num_pix, 2)) * 1e-5
    sens = rng.standard_normal((NUM_WL, num_pix, 2, NUM_SEG, NUM_ZERN)) * 1e-4
    axis = (np.arange(dark_zone.shape[1]) - 2.5) * PIXEL_SCALE
    fits.writeto(tmp_path / "E0.fits", e0)
    fits.writeto(tmp_path / "sensitivities.fits", sens)
    fits.writeto(tmp_path / "dark_zone.fits", dark_zone.astype(np.uint8))
    fits.writeto(tmp_path / "detector_axis.fits", axis)
    return tmp_path, e0, sens


class TestLoadHwoSim:
    def test_assembles_complex_fields(self, delivery_dir, grid):
        path, e0, sens = delivery_dir
        d = load_hwo_sim(
            path,
            wavelengths_nm=WAVELENGTHS_NM,
            dtype=np.complex128,
            frame=Frame(550.0, 6.5, "circumscribed"),
        )
        np.testing.assert_array_equal(d["E0"], e0[..., 0] + 1j * e0[..., 1])
        np.testing.assert_array_equal(d["G"], sens[:, :, 0] + 1j * sens[:, :, 1])
        np.testing.assert_array_equal(d["dark_zone"], grid[0])
        assert d["dark_zone"].dtype == bool
        assert d["grid"].step == pytest.approx(PIXEL_SCALE)
        assert d["grid"].frame == Frame(550.0, 6.5, "circumscribed")
        np.testing.assert_allclose(
            d["grid"].coordinates().x[0],
            d["detector_axis"],
            rtol=0,
            atol=np.finfo(float).eps,
        )
        np.testing.assert_array_equal(d["wavelengths_nm"], WAVELENGTHS_NM)

    def test_slices_leading_noll_terms(self, delivery_dir):
        path, _, sens = delivery_dir
        d = load_hwo_sim(
            path,
            wavelengths_nm=WAVELENGTHS_NM,
            num_zern=2,
            frame=Frame(550.0, 6.5, "circumscribed"),
        )
        assert d["G"].shape == (NUM_WL, sens.shape[1], NUM_SEG, 2)
        expected = sens[:, :, 0, :, :2] + 1j * sens[:, :, 1, :, :2]
        expected = expected.astype(np.complex64)
        np.testing.assert_array_equal(d["G"], expected)

    def test_keeps_selected_wavelengths(self, delivery_dir):
        """Fails if a discarded wavelength is narrowed before selection.

        Args:
            delivery_dir: Synthetic FITS directory and source planes.
        """
        path, e0, _ = delivery_dir
        full = load_hwo_sim(
            path,
            wavelengths_nm=WAVELENGTHS_NM,
            frame=Frame(550.0, 6.5, "circumscribed"),
        )
        e0[1, 0, 0] = 2.0 * float(np.finfo(np.float32).max)
        fits.writeto(path / "E0.fits", e0, overwrite=True)
        d = load_hwo_sim(
            path,
            wavelengths_nm=WAVELENGTHS_NM,
            wl_indices=(2, 0),
            frame=Frame(550.0, 6.5, "circumscribed"),
        )
        np.testing.assert_array_equal(d["E0"], full["E0"][[2, 0]])
        np.testing.assert_array_equal(d["G"], full["G"][[2, 0]])
        np.testing.assert_array_equal(d["wavelengths_nm"], WAVELENGTHS_NM[[2, 0]])

    @pytest.mark.parametrize("nominal", [True, False], ids=["E0", "gain"])
    def test_refuses_selected_field_overflow(self, delivery_dir, nominal):
        """Fails if a finite FITS component turns infinite or zero in complex64 storage,
        or loses its imaginary part in a real one.

        Args:
            delivery_dir: Synthetic FITS directory and source planes.
            nominal: Inject overflow in E0 or in the modal sensitivity.
        """
        path, e0, sens = delivery_dir
        large = 2.0 * float(np.finfo(np.float32).max)
        if nominal:
            e0[1, 0, 0] = large
            fits.writeto(path / "E0.fits", e0, overwrite=True)
        else:
            sens[1, 0, 1, 0, 0] = large
            fits.writeto(path / "sensitivities.fits", sens, overwrite=True)
        kwargs = dict(
            wavelengths_nm=WAVELENGTHS_NM,
            wl_indices=(1,),
            frame=Frame(550.0, 6.5, "circumscribed"),
        )
        with pytest.raises(ValueError, match="must fit finite complex64"):
            load_hwo_sim(path, **kwargs)
        if nominal:
            e0[1, 0] = 0.0, 1e-50
            fits.writeto(path / "E0.fits", e0, overwrite=True)
            with pytest.raises(ValueError, match="underflow to zero in complex64"):
                load_hwo_sim(path, **kwargs)
            with pytest.raises(ValueError, match="dtype must be complex"):
                load_hwo_sim(path, dtype=np.float64, **kwargs)

    def test_detector_spacing_uses_axis_offsets(self, delivery_dir):
        """Fails if a translated detector axis changes the uniformity decision, or is
        placed on the other side of the star.

        Args:
            delivery_dir: Synthetic FITS directory and source planes.
        """
        path = delivery_dir[0]
        axis = 2.0**20 + np.arange(6) * PIXEL_SCALE
        kwargs = dict(
            wavelengths_nm=WAVELENGTHS_NM, frame=Frame(550.0, 6.5, "circumscribed")
        )
        for shift, accepted in ((2.0**-20, True), (0.0625, False), (0.25, False)):
            perturbed = axis.copy()
            perturbed[3] += shift
            fits.writeto(path / "detector_axis.fits", perturbed, overwrite=True)
            if accepted:
                grid = load_hwo_sim(path, **kwargs)["grid"]
                assert grid.step == PIXEL_SCALE
                # A camera far off the axis: the star is where the axis has its zero.
                np.testing.assert_allclose(grid.coordinates().x[0], axis, rtol=1e-6)
            else:
                with pytest.raises(ValueError, match="detector_axis"):
                    load_hwo_sim(path, **kwargs)
        fits.writeto(path / "detector_axis.fits", axis[::-1], overwrite=True)
        with pytest.raises(ValueError, match="must be ascending"):
            load_hwo_sim(path, **kwargs)

    def test_rejects_a_wavelength_grid_of_the_wrong_length(self, delivery_dir):
        with pytest.raises(ValueError, match="wavelengths"):
            load_hwo_sim(
                delivery_dir[0],
                wavelengths_nm=WAVELENGTHS_NM[:2],
                frame=Frame(550.0, 6.5, "circumscribed"),
            )

    def test_rejects_the_files_of_two_runs(self, delivery_dir):
        """Fails if slopes at one wavelength more pass where two are chosen by index."""
        path, _, sens = delivery_dir
        sens = np.concatenate([sens[:1], sens])
        fits.writeto(path / "sensitivities.fits", sens, overwrite=True)
        with pytest.raises(ValueError, match="not of one run"):
            load_hwo_sim(
                path,
                wavelengths_nm=WAVELENGTHS_NM,
                wl_indices=(2, 0),
                frame=Frame(550.0, 6.5, "circumscribed"),
            )


class TestSegmentZernikeSeries:
    def test_reshapes_slices_and_sorts(self):
        """Sorting keeps exact host knots within one float32 spacing."""
        origin = 2.0**26
        times = origin + np.array([2.0, 0.0, 1.0])
        flat = np.arange(3 * NUM_SEG * 5, dtype=float).reshape(3, NUM_SEG * 5)
        t, c = segment_zernike_series(times, flat, num_seg=NUM_SEG, num_zern=3)
        np.testing.assert_array_equal(t - origin, [0.0, 1.0, 2.0])
        expected = flat.reshape(3, NUM_SEG, 5)[[1, 2, 0], :, :3]
        np.testing.assert_array_equal(c, expected)

    def test_recenter_removes_the_window_mean(self):
        """Bound the residual mean by centering, storage and reduction roundoff."""
        flat = np.random.default_rng(5).standard_normal((6, NUM_SEG * 3))
        _, c = segment_zernike_series(
            np.arange(6.0), flat, num_seg=NUM_SEG, recenter=True
        )
        scale = np.max(abs(flat), axis=0).reshape(c.shape[1:])
        # Mean, subtraction and storage round once, in addition to the sum.
        bound = roundoff(scale, n_ops=3, dtype=c.dtype) + sum_roundoff(
            scale, len(flat), dtype=c.dtype
        )
        assert np.all(np.abs(np.asarray(c).mean(axis=0)) <= bound)

    @pytest.mark.parametrize(
        ("times", "shape", "num_zern", "match"),
        [
            (np.arange(4.0), (3, 6), None, "frames"),
            (np.arange(3.0), (3, 7), None, "divisible"),
            (np.arange(3.0), (3, 6), 4, "Zernikes"),
        ],
    )
    def test_rejects_inconsistent_series(self, times, shape, num_zern, match):
        with pytest.raises(ValueError, match=match):
            segment_zernike_series(
                times, np.zeros(shape), num_seg=NUM_SEG, num_zern=num_zern
            )
