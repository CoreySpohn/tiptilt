"""Scale and boundary checks for user-supplied drift covariances."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import COARSEST, eps

from tiptilt.speckle import (
    _psd_sqrt,
    random_walk_trajectory,
)


def test_tiny_indefinite_block_is_rejected():
    """A correlation of two is impossible at every variance scale."""
    invalid = 1e-12 * np.array([[1, 2], [2, 1]])
    with pytest.raises(ValueError, match="semidefinite"):
        random_walk_trajectory(invalid, key=jax.random.PRNGKey(0), times_s=[0, 1])
    for wrong, message in (
        (np.diag([1.0, np.nan]), "must be finite"),
        (np.ones((1, 2)), "square"),
        (np.eye(2) * 1j, "must be real"),
        (jnp.eye(2) * 1j, "must be real"),
    ):
        with pytest.raises(ValueError, match=message):
            random_walk_trajectory(wrong, key=jax.random.PRNGKey(0), times_s=[0, 1])


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("kind", ["positive", "symmetric", "opposite signs"])
def test_covariance_boundary_uses_common_resolution(compiled, kind):
    """Admit the coarsest-grid boundary and reject an exact excess above it.

    Symmetry allows one entry epsilon and the eigensolver allows two
    spectral epsilons for two modes. Opposite signs can hide an exact excess
    even when both entries lie on the float32 grid.

    Args:
        compiled: Test both a host closure and a traced array if true.
        kind: Covariance admission boundary to probe.
    """

    def evaluate(matrix):
        return random_walk_trajectory(matrix, key=jax.random.key(0), times_s=[0, 1])

    array_read = jax.jit(evaluate) if compiled else evaluate

    def host_read(matrix):
        if compiled:
            return jax.jit(lambda: evaluate(matrix))()
        return evaluate(matrix)

    threshold = np.float32(-2 * eps(COARSEST) if kind == "positive" else eps(COARSEST))
    direction = np.copysign(np.inf, float(threshold))
    matrix = np.eye(2)
    index = (1, 1) if kind == "positive" else (0, 1)
    boundary = (float(threshold),)
    if kind != "opposite signs":
        boundary += (np.nextafter(float(threshold), direction),)
    for value in boundary:
        matrix[index] = value
        assert np.isfinite(host_read(matrix)).all()
        assert np.isfinite(array_read(jnp.asarray(matrix))).all()
    if kind == "opposite signs":
        matrix[0, 1] = threshold
        matrix[1, 0] = -(2.0**-50)
    else:
        matrix[index] = np.nextafter(threshold, np.float32(direction))
    with pytest.raises(ValueError, match="semidefinite"):
        host_read(matrix)
    with pytest.raises((RuntimeError, ValueError), match="semidefinite"):
        np.asarray(array_read(jnp.asarray(matrix)))


def test_covariance_root_does_not_overflow_large_finite_entries(precision):
    """The diagonal and its square root are dyadic and exactly representable.

    Args:
        precision: Real floating dtype of the active test lane.
    """
    root = 1.5 * 2.0 ** (np.finfo(precision).maxexp // 2 - 1)
    matrix = jnp.asarray(np.eye(2) * root**2)
    factor = _psd_sqrt(matrix)
    np.testing.assert_array_equal(factor @ factor.T, matrix)


def test_subnormal_indefinite_covariance_is_rejected(precision):
    """The smallest subnormal matrix with correlation two is indefinite.

    Args:
        precision: Real floating dtype of the active test lane.
    """
    matrix = (
        np.array([[1, 2], [2, 1]], dtype=precision)
        * np.finfo(precision).smallest_subnormal
    )
    with pytest.raises(ValueError, match="semidefinite"):
        random_walk_trajectory(
            jnp.asarray(matrix), key=jax.random.key(0), times_s=[0, 1]
        )


def test_compiled_single_sample_walk_checks_its_diffusion():
    """An indefinite diffusion cannot define a walk, even at its origin."""

    @jax.jit
    def start(diffusion):
        return random_walk_trajectory(diffusion, key=jax.random.key(0), times_s=[0])

    with pytest.raises(RuntimeError, match="semidefinite"):
        np.asarray(start(jnp.asarray([[1.0, 2.0], [2.0, 1.0]])))
