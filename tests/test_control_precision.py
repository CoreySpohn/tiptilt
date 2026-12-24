"""Precision requirements of the control, design and sensing interfaces."""

import re

import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import canonical
from hwoutils.precision import PrecisionError
from scenes import wfs_plus_science

import tiptilt as tt


@pytest.fixture
def refuses():
    """Return a check that a float32 input is refused with the way to convert it."""

    def check(operation, *args, through=None, **kwargs):
        name = through or operation.__qualname__
        with pytest.raises(
            PrecisionError,
            match=rf"{re.escape(name)} requires float64.*canonical",
        ):
            operation(*args, **kwargs)

    return check


@pytest.fixture(scope="module")
def scenario():
    setup = wfs_plus_science(n_steps=1)
    setup.params["input_field"] = canonical(
        setup.params["input_field"], precision="float32"
    )
    return setup


def test_sensing_requires_float64(refuses, scenario):
    """Fails if a probe design or field reconstruction accepts float32 data.

    Args:
        refuses: Checks the precision error and the remedy for this lane.
        scenario: Forked optical system with a float32 entrance field.
    """
    basis = scenario.params["system"].trunk.stage("shared_dm").basis
    narrow = canonical(basis, precision="float32")
    refuses(tt.probe_set, narrow, amplitude_nm=1.0, light=None)
    probe_fields = jnp.ones((2, 1), dtype=jnp.complex64)
    refuses(tt.pairwise_estimate, probe_fields, probe_fields.real)
    refuses(
        tt.zwfs_reconstruct, probe_fields.real, probe_fields.real, probe_fields.real
    )


def test_lowfs_calibration_requires_float64(refuses, scenario):
    """Fails if the low-order calibration reaches its simulation in float32."""
    p = scenario.params
    args = p["system"], p["input_field"]
    refuses(tt.lowfs_calibrate, *args, arm="wfs", stage="shared_dm")


@pytest.mark.float64_only(reason="host inputs to wavefront reconstruction")
def test_host_storage_width_preserves_the_float64_solve():
    """Fails if float32 storage rounds away the small eigenvalue of the Gram matrix.

    The dyadic inputs are exactly representable in both storage widths, so
    converting before forming the normal equations gives bitwise equal results.
    """
    response = np.array([[1.0, 1.0], [1.0, 1.0 + 2.0**-12]])
    signal = response @ np.array([1.0, -1.0])
    probe = ((response[:, 0] + 1j * response[:, 1]) / 4.0)[:, None]
    reference = tt.pairwise_estimate(probe, signal[:, None])
    stored = tt.pairwise_estimate(
        probe.astype(np.complex64), signal.astype(np.float32)[:, None]
    )
    np.testing.assert_array_equal(stored, reference)
    image = signal.astype(np.float32)
    stored = tt.zwfs_reconstruct(
        image, np.zeros_like(image), response.astype(np.float32)
    )
    reference = tt.zwfs_reconstruct(signal, np.zeros_like(signal), response)
    np.testing.assert_array_equal(stored, reference)
    assert np.all(np.isfinite(reference))


def test_kalman_requires_float64(refuses):
    """Fails if the recursive filter creates or updates a float32 covariance.

    Args:
        refuses: Checks the precision error and the remedy for this lane."""
    field_vector = jnp.ones(1, dtype=jnp.complex64)
    variance = jnp.ones((), dtype=jnp.float32)
    refuses(
        tt.KalmanFieldEstimator.init,
        1,
        initial_variance=variance,
        process_noise=0.1,
        measurement_noise=0.1,
    )
    prior = tt.KalmanFieldEstimator(
        jnp.zeros((1, 2)), jnp.eye(2)[None] * variance, 0.1, 0.1
    )
    refuses(prior.update, field_vector, field_vector.real)
