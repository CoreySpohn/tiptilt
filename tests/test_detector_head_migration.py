"""The detector-head interface is used through its public contract only."""

import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from optixstuff import GaussianDetector

from tiptilt.maintenance import make_detector

SRC = Path(__file__).resolve().parents[1] / "src"


def test_src_reads_no_removed_detector_interface():
    """No source file reads a photon-counting flag or names the removed class."""
    pattern = re.compile(
        r"\.photon_counting\b|ReparameterizedDetector|\.fisher_root\(|"
        r"\.log_prob\s+is\b"
    )
    files = list(SRC.rglob("*.py"))
    assert files
    hits = [
        f"{path.relative_to(SRC)}:{number}"
        for path in files
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]
    assert hits == []


def test_make_detector_draws_with_the_gaussian_head():
    """The maintenance detector runs on a GaussianDetector and keeps the mean."""
    image = jnp.asarray([[1.0, 0.5], [0.1, 0.0]])
    detector = make_detector(
        wavelength_nm=500.0,
        flux=1e4,
        reference_peak=1.0,
        detector_model=GaussianDetector(pixel_scale_arcsec=0.01, shape=image.shape),
    )
    keys = jax.random.split(jax.random.PRNGKey(0), 400)
    draws = jax.vmap(lambda key: detector(image, key))(keys)
    np.testing.assert_allclose(np.asarray(draws.mean(axis=0)), image, atol=0.02)
