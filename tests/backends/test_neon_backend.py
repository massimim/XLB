"""
Smoke coverage for the NEON compute backend.

NEON is XLB's public name for the multi-GPU backend implemented on Carbon. These tests cover
the parts of the NEON path that need no boundary condition: ``xlb.init`` starting the Carbon
runtime, grid and field allocation, the device-side fill and host read-back, the upload of a
host array, and operator kernel construction. The thermal and multiphysics features are
compared against Warp in ``tests/thermal/test_thermal_neon.py``.

Skipped when ``carbon`` is not importable or when no CUDA device is available.
"""

import pytest

carbon = pytest.importorskip("carbon", reason="carbon is not importable; build it and put carbon/py on PYTHONPATH")

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

import xlb  # noqa: E402
from xlb.compute_backend import ComputeBackend  # noqa: E402
from xlb.grid import grid_factory  # noqa: E402
from xlb.precision_policy import PrecisionPolicy  # noqa: E402

GRID_SHAPE = (16, 16, 16)
CARDINALITY = 19
FILL_VALUE = 2.5


@pytest.fixture(scope="module", autouse=True)
def neon_env():
    """Initialize XLB on the NEON backend once for the module."""
    wp.init()
    if wp.get_cuda_device_count() == 0:
        pytest.skip("the NEON backend requires a CUDA device")

    precision_policy = PrecisionPolicy.FP32FP32
    xlb.init(
        velocity_set=xlb.velocity_set.D3Q19(precision_policy=precision_policy, compute_backend=ComputeBackend.NEON),
        default_backend=ComputeBackend.NEON,
        default_precision_policy=precision_policy,
    )


def test_neon_grid_shape():
    grid = grid_factory(GRID_SHAPE, compute_backend=ComputeBackend.NEON)
    assert grid.shape == GRID_SHAPE, "NEON grid shape is incorrect"


def test_neon_field_cardinality():
    grid = grid_factory(GRID_SHAPE, compute_backend=ComputeBackend.NEON)
    f = grid.create_field(cardinality=CARDINALITY)
    assert f.components == CARDINALITY, "NEON field cardinality is incorrect"


def test_neon_field_fill_value():
    """Fill on the device, then read back on the host.

    Exercises allocation, the fill kernel, and the device-to-host transfer.
    """
    grid = grid_factory(GRID_SHAPE, compute_backend=ComputeBackend.NEON)
    f = grid.create_field(cardinality=CARDINALITY, fill_value=FILL_VALUE)
    values = f.to_numpy()
    assert values.shape == (CARDINALITY, *GRID_SHAPE)
    np.testing.assert_array_equal(values, FILL_VALUE)


def test_neon_field_from_numpy():
    grid = grid_factory(GRID_SHAPE, compute_backend=ComputeBackend.NEON)
    array = np.random.default_rng(0).random((3, *GRID_SHAPE)).astype(np.float32)
    np.testing.assert_array_equal(grid.field_from_numpy(array).to_numpy(), array)
    broadcast = grid.field_from_numpy(np.array([1.0, 2.0, 3.0])).to_numpy()
    np.testing.assert_array_equal(broadcast[:, 4, 5, 6], [1.0, 2.0, 3.0])


def test_neon_operator_kernel_construction():
    """Operators must produce a NEON functional and container, not Warp ones."""
    from xlb.operator.equilibrium import QuadraticEquilibrium

    op = QuadraticEquilibrium(compute_backend=ComputeBackend.NEON)
    assert op.neon_functional is not None, "NEON functional was not constructed"
    assert op.neon_container is not None, "NEON container was not constructed"
