"""Tests for the coefficient access of a tabulated speckle field."""

import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch
from optixstuff import (
    FocalResponse,
)
from optixstuff.grids import Frame, PixelGrid

from tiptilt.speckle import TabulatedSpeckleField

EPOCH = Epoch()

# input_energy / pixel_scale_lod**2 = 1.0: unit flux-fraction normalization
# for every 0.25-lambda/D channel below.
_E_IN = 0.25**2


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
