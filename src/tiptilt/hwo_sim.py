"""A reader of the hwo_sim linear E-field format, as the star of a camera.

hwo_sim writes the two ingredients of the linear speckle model
``I(t) = |E_nom + G eps(t)|^2`` as FITS files in one directory::

    E0.fits             E_nom, sqrt(contrast)
                        (num_wl, num_dz_pix, re/im)
    sensitivities.fits  G, sqrt(contrast) per nm RMS wavefront error
                        (num_wl, num_dz_pix, re/im, num_seg, num_zern)
    dark_zone.fits      (ny, nx) mask; its True pixels, in C order, are the
                        pixel axis of the two files above
    detector_axis.fits  (nx,) focal-plane sample positions in lambda/D

:func:`load_hwo_sim` reads them, and :func:`hwo_sim_star` makes them into an optic
for a camera whose telescope has a ``WavefrontHistory``. There is no data outside the
dark zone, and a pixel that would need some is marked as unknown.

The format carries no drift ``eps(t)``. :func:`segment_zernike_series` shapes a flat
per-(segment, Zernike) coefficient series, such as a fit of a structural-thermal
wavefront history to the format's own basis, into the rows of a history.
"""

import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from hwoutils.leaves import require_range
from hwoutils.numerics import is_uniform
from jax.typing import ArrayLike
from jaxtyping import Array
from optixstuff.delivered_star import DeliveredStar
from optixstuff.grids import Frame, PixelGrid
from optixstuff.optics import AbstractOptics
from optixstuff.spectral import Band


def _complex_plane(real, imag, dtype):
    """Pack selected FITS components into checked host complex storage.

    Args:
        real: Real field samples.
        imag: Imaginary field samples.
        dtype: Requested complex storage dtype.

    Returns:
        Complex field at the requested precision.

    Raises:
        ValueError: If the dtype is real or a component does not fit.
    """
    dtype = np.dtype(dtype)
    if dtype.kind != "c":
        raise ValueError("dtype must be complex")
    field = np.empty(real.shape, dtype=dtype)
    for before, after in ((real, field.real), (imag, field.imag)):
        with np.errstate(over="ignore", under="ignore"):
            after[...] = before
        if not np.all(np.isfinite(after)):
            raise ValueError(f"field components must fit finite {dtype} storage")
        if before.dtype.itemsize > after.dtype.itemsize and np.any(
            (before != 0) & (after == 0)
        ):
            raise ValueError(f"field components underflow to zero in {dtype} storage")
    return field


def load_hwo_sim(
    data_dir: Path | str,
    *,
    wavelengths_nm: ArrayLike,
    frame: Frame,
    num_zern: int | None = None,
    wl_indices: tuple[int, ...] | None = None,
    dtype: type = np.complex64,
) -> dict:
    """Load an hwo_sim linear E-field directory, sliced to bound memory.

    The sensitivity matrix stores the real and imaginary parts of every (segment,
    Zernike) column at every wavelength and dark-zone pixel. The loader slices the
    memory-mapped array before packing the selected components into complex values. By
    default it keeps every column.

    Args:
        data_dir: Directory holding E0.fits, sensitivities.fits,
            dark_zone.fits and detector_axis.fits.
        wavelengths_nm: The wavelength of each E0 plane, in nanometers. The
            files do not record it; it is the filter definition of the
            hwo_sim run that wrote them.
        frame: Diameter convention and reference wavelength from run provenance.
        num_zern: Keep only the first ``num_zern`` Zernike TERMS per segment,
            Noll-ordered. Terms are not radial orders: 11 means Noll 1-11,
            radial orders 0-3 complete plus spherical. None keeps all.
        wl_indices: Wavelength indices to keep. None keeps all.
        dtype: Complex dtype for the loaded fields, complex64 by default.

    Returns:
        Dict with keys ``E0`` (num_wl, num_pix), ``G`` (num_wl, num_pix,
        num_seg, num_zern), ``dark_zone`` (ny, nx) bool, ``detector_axis``
        (nx,) in lambda/D, ``wavelengths_nm``, and ``grid`` with its Frame.

    Raises:
        ValueError: If the detector axis is nonfinite, nonuniform, not strictly
            increasing, shorter than two samples, or inconsistent with the mask width.
            Also raised for a wavelength count mismatch, inconsistent leading field
            axes, an out-of-range term count, a real output dtype, or a selected
            component that does not fit that dtype.
    """
    data_dir = Path(data_dir)
    dark_zone = fits.getdata(data_dir / "dark_zone.fits").astype(bool)
    axis = np.asarray(
        fits.getdata(data_dir / "detector_axis.fits"), dtype=float
    ).ravel()
    if (
        axis.size != dark_zone.shape[1]
        or axis.size < 2
        or not np.all(np.isfinite(axis))
        or not np.all(axis[1:] > axis[:-1])
        or not is_uniform(axis - axis[0])
    ):
        raise ValueError("detector_axis must be ascending and uniformly sampled")
    step = float(np.mean(np.diff(axis)))
    # The format uses the same coordinate origin and spacing on both axes.
    grid = PixelGrid.regular(
        dark_zone.shape,
        step,
        "lod",
        center=(-axis[0] / step, -axis[0] / step),
        frame=frame,
    )

    e0_raw = fits.getdata(data_dir / "E0.fits")
    wl_nm = np.asarray(wavelengths_nm, dtype=float)
    if e0_raw.shape[0] != wl_nm.size:
        raise ValueError(
            f"E0 has {e0_raw.shape[0]} wavelengths but wavelengths_nm has "
            f"{wl_nm.size}; pass the filter definition of the run that wrote "
            "these files."
        )
    if wl_indices is not None:
        keep = np.asarray(wl_indices, dtype=int)
        e0_raw = e0_raw[keep]
        wl_nm = wl_nm[keep]
    e0 = _complex_plane(e0_raw[..., 0], e0_raw[..., 1], dtype)

    z_slice = slice(None) if num_zern is None else slice(0, num_zern)
    with fits.open(data_dir / "sensitivities.fits", memmap=True) as hdul:
        raw = hdul[0].data  # (wl, pix, re/im, seg, zern)
        planes = (np.size(wavelengths_nm), *e0_raw.shape[1:])
        if raw.shape[:3] != planes:
            raise ValueError(
                f"sensitivities.fits begins with the axes {raw.shape[:3]} and E0.fits "
                f"has {planes}: the two are not of one run"
            )
        if num_zern is not None:
            require_range("num_zern", num_zern, 1, raw.shape[-1])
        if wl_indices is None:
            block = np.asarray(raw[:, :, :, :, z_slice])
        else:
            block = np.stack([np.asarray(raw[i, :, :, :, z_slice]) for i in wl_indices])
    g = _complex_plane(block[:, :, 0], block[:, :, 1], dtype)
    del block

    return {
        "E0": e0,
        "G": g,
        "dark_zone": dark_zone,
        "detector_axis": axis,
        "wavelengths_nm": wl_nm,
        "grid": grid,
    }


def segment_zernike_series(
    time_s: ArrayLike,
    coefficients: ArrayLike,
    *,
    num_seg: int,
    num_zern: int | None = None,
    recenter: bool = False,
) -> tuple[Array, Array]:
    """Shape a flat per-(segment, Zernike) series for the tabulated drift.

    The slicing must match the ``num_zern`` passed to :func:`load_hwo_sim` exactly, or
    the coefficients contract against the wrong Jacobian columns even when the total
    number of modes agrees. Both orderings are the format's own: the flat mode axis is
    ``(segment, Zernike)`` in C order and the Zernike axis is Noll-ordered, so a
    leading slice of each is the subset the loader's ``[..., :num_zern]`` keeps.

    Args:
        time_s: Sample times, (T,) seconds.
        coefficients: The series, (T, num_seg * Z) in nm RMS wavefront error,
            with Z Zernike terms per segment.
        num_seg: Number of segments.
        num_zern: Keep the first this many Noll terms per segment. None keeps
            all Z.
        recenter: Subtract the unweighted mean of the sampled rows, so
            ``eps = 0`` is the sample average rather than the series' own zero. Leave
            it False when the series is already referenced to the wavefront ``E_nom``
            was computed at and the question is the departure from it; set it when the
            question is the spread about a maintained mean.

    Returns:
        Tuple ``(time_s, coefficients)``, shaped ``(T,)`` and
        ``(T, num_seg, num_zern)``, sorted by time. The times remain on
        the host in binary64.

    Raises:
        ValueError: If the lengths disagree, the mode count does not divide
            into ``num_seg`` segments, or ``num_zern`` lies outside 1 through Z.
    """
    time_s = np.asarray(time_s, dtype=float).ravel()
    coeffs = np.asarray(coefficients, dtype=float)
    if coeffs.shape[0] != time_s.size:
        raise ValueError(
            f"coefficients has {coeffs.shape[0]} frames but time_s has {time_s.size}"
        )
    if coeffs.shape[1] % num_seg:
        raise ValueError(
            f"{coeffs.shape[1]} modes is not divisible by {num_seg} segments"
        )
    coeffs = coeffs.reshape(time_s.size, num_seg, -1)
    if num_zern is not None:
        if not 1 <= num_zern <= coeffs.shape[2]:
            raise ValueError(
                f"asked for {num_zern} Zernikes but the series has "
                f"{coeffs.shape[2]} per segment"
            )
        coeffs = coeffs[:, :, :num_zern]
    if recenter:
        coeffs = coeffs - coeffs.mean(axis=0, keepdims=True)
    order = np.argsort(time_s)
    return time_s[order], jnp.asarray(coeffs[order])


def hwo_sim_star(
    delivery: dict,
    rest: AbstractOptics,
    *,
    contrast_to_flux_fraction: float,
    reach_nm: ArrayLike,
    diameter_arcsec: float,
    band: Band | None = None,
) -> DeliveredStar:
    """Make a delivery into an optic, which plays a history of the wavefront.

    ::

        delivery = load_hwo_sim(folder, wavelengths_nm=nms, frame=frame, num_zern=11)
        star = hwo_sim_star(
            delivery, package, contrast_to_flux_fraction=peak, reach_nm=1.0,
            diameter_arcsec=0.0,
        )
        time_s, nm = segment_zernike_series(time_s, series, num_seg=19, num_zern=11)
        nm = nm.reshape(len(nm), -1)
        history = WavefrontHistory(star.names, start_s + time_s, nm, held="linear")

    The files hold the dark zone only. A pixel that needs a sample from outside of it is
    marked as unknown, and holds no zero that could pass for a dark one.

    Args:
        delivery: What :func:`load_hwo_sim` returns.
        rest: The optic for planets, dust and sky, such as a table of images.
        contrast_to_flux_fraction: Share of a star's light, of all that falls onto the
            entrance pupil, that the brightest pixel of its image without the mask gets,
            for a pixel as large as the samples here. It takes the files' contrast to
            light, and nothing else does.
        reach_nm: How far a mode may move before the files are no longer the truth. They
            do not say.
        diameter_arcsec: Diameter of the star that the files were made for, 0 for a
            point. They do not say that either.
        band: Wavelengths to use it for, or None for those between the delivered ones.

    Returns:
        The optic. Its modes are named after the segment, from 0, and the Noll index,
        from 1, in the order of the files.
    """
    e0, gain, grid = delivery["E0"], delivery["G"], delivery["grid"]
    wavelengths_nm = np.asarray(delivery["wavelengths_nm"], dtype=float)
    order, (segments, terms) = np.argsort(wavelengths_nm), gain.shape[2:]
    # The files are per pixel, and the optic takes light per square lambda/D.
    root = math.sqrt(contrast_to_flux_fraction / grid.pixel_area)
    response = np.moveaxis(gain.reshape(*gain.shape[:2], -1), 2, 0)[:, order, None]
    response *= root  # the line above made a copy, and another one may not fit
    return DeliveredStar(
        rest,
        grid=grid,
        wavelengths_nm=wavelengths_nm[order],
        names=[
            f"segment {i}, Noll {j + 1}" for i in range(segments) for j in range(terms)
        ],
        field=root * e0[order, None],
        response=response,
        reach_nm=reach_nm,
        diameter_arcsec=diameter_arcsec,
        band=band,
        known=delivery["dark_zone"],
    )
