"""Precision requirements of the sensing interfaces."""

import re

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
    """Fails if a probe design accepts float32 data.

    Args:
        refuses: Checks the precision error and the remedy for this lane.
        scenario: Forked optical system with a float32 entrance field.
    """
    basis = scenario.params["system"].trunk.stage("shared_dm").basis
    narrow = canonical(basis, precision="float32")
    refuses(tt.probe_set, narrow, amplitude_nm=1.0, light=None)


def test_lowfs_calibration_requires_float64(refuses, scenario):
    """Fails if the low-order calibration reaches its simulation in float32."""
    p = scenario.params
    args = p["system"], p["input_field"]
    refuses(tt.lowfs_calibrate, *args, arm="wfs", stage="shared_dm")
