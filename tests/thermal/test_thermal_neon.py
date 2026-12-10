"""
NEON (Carbon) backend tests of the thermal and multiphysics features.

Every case runs on Warp first and then on NEON in the same process, and the two must agree to
round-off: the NEON kernels mirror the Warp ones operation by operation. Every domain face
carries a boundary condition, since out-of-domain pulls wrap periodically on Warp but read 0
on NEON. Running all the NEON cases in one process also checks that kernels differing only
in the constants they capture (such as a Dirichlet value) are not reused for one another.
"""

import pytest

pytest.importorskip("carbon")

import numpy as np
import warp as wp
import xlb
import xlb.velocity_set
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.operator.boundary_condition import HalfwayBounceBackBC, ScalarDirichletBC, ScalarNeumannBC, ScalarOutflowBC
from xlb.operator.stepper import IncompressibleNavierStokesStepper, ScalarTransportStepper, ThermalStepper
from xlb.multiphysics import AdvectionCoupling, BoussinesqCoupling, CoupledSolver, FlowModule, ScalarModule
from xlb.precision_policy import PrecisionPolicy

SHAPE = (12, 10, 8)
OMEGA = 1.2
NUM_STEPS = 40
TOLERANCE = {PrecisionPolicy.FP64FP64: 1e-12, PrecisionPolicy.FP32FP32: 1e-6}


def init_grid(compute_backend, precision_policy, device_list=None):
    flow_velocity_set = xlb.velocity_set.D3Q19(precision_policy=precision_policy, compute_backend=compute_backend)
    xlb.init(velocity_set=flow_velocity_set, default_backend=compute_backend, default_precision_policy=precision_policy)
    backend_config = {"device_list": device_list} if compute_backend == ComputeBackend.NEON and device_list else None
    return grid_factory(SHAPE, compute_backend=compute_backend, backend_config=backend_config)


def upload(grid, compute_backend, array, precision_policy):
    array = np.asarray(array, dtype=np.float64)
    if compute_backend == ComputeBackend.NEON:
        return grid.field_from_numpy(array, dtype=precision_policy.store_precision)
    return wp.array(np.ascontiguousarray(array), dtype=precision_policy.store_precision.wp_dtype)


def download(field, compute_backend):
    wp.synchronize()
    if compute_backend == ComputeBackend.NEON:
        return field.to_numpy()
    return field.numpy()


def boundary_indices(shape):
    """Inlet (x = 0), outlet (x = nx - 1 without its edges) and the remaining boundary nodes."""
    nx, ny, nz = shape
    x, y, z = np.indices(shape).reshape(3, -1)
    on_boundary = (x == 0) | (x == nx - 1) | (y == 0) | (y == ny - 1) | (z == 0) | (z == nz - 1)
    inlet = x == 0
    outlet = (x == nx - 1) & (y > 0) & (y < ny - 1) & (z > 0) & (z < nz - 1)
    walls = on_boundary & ~inlet & ~outlet

    def as_indices(mask):
        return [x[mask].tolist(), y[mask].tolist(), z[mask].tolist()]

    return as_indices(inlet), as_indices(outlet), as_indices(walls)


def scalar_case(
    compute_backend,
    precision_policy=PrecisionPolicy.FP64FP64,
    collision_type="BGK",
    reaction=False,
    outflow_u_conv=None,
    wall_flux=0.0,
    inlet_value=1.0,
    thermal=False,
    device_list=None,
):
    """Advection-diffusion(-reaction) of a scalar through a box, returning g and phi."""
    grid = init_grid(compute_backend, precision_policy, device_list)
    velocity_set = xlb.velocity_set.D3Q7(precision_policy=precision_policy, compute_backend=compute_backend)
    inlet, outlet, walls = boundary_indices(SHAPE)
    outlet_bc = (
        ScalarOutflowBC(u_conv=outflow_u_conv, flow_direction=0, indices=outlet)
        if outflow_u_conv is not None
        else ScalarDirichletBC(value=0.0, indices=outlet)
    )
    bcs = [ScalarDirichletBC(value=inlet_value, indices=inlet), outlet_bc, ScalarNeumannBC(flux=wall_flux, indices=walls)]
    if thermal:
        stepper = ThermalStepper(grid=grid, boundary_conditions=bcs, velocity_set=velocity_set)
    else:
        stepper = ScalarTransportStepper(
            grid=grid, boundary_conditions=bcs, velocity_set=velocity_set, collision_type=collision_type, reaction=reaction
        )

    rng = np.random.default_rng(7)
    phi_init = 0.5 + 0.1 * rng.random((1, *SHAPE))
    u_np = 0.01 * rng.standard_normal((3, *SHAPE))
    u_np[0] += 0.04
    u = upload(grid, compute_backend, u_np, precision_policy)
    source = upload(grid, compute_backend, 1e-3 * rng.random((1, *SHAPE)), precision_policy)
    reaction_field = upload(grid, compute_backend, -0.01 * rng.random((1, *SHAPE)), precision_policy) if reaction else None

    g_0, g_1, bc_mask, missing_mask = stepper.prepare_fields(phi_init)
    phi = None if thermal else grid.create_field(cardinality=1, dtype=precision_policy.store_precision)
    for step in range(NUM_STEPS):
        if thermal:
            g_0, g_1 = stepper(g_0, g_1, u, source, bc_mask, missing_mask, OMEGA, step)
        else:
            g_0, g_1, phi = stepper(g_0, g_1, u, source, bc_mask, missing_mask, OMEGA, step, reaction=reaction_field, phi=phi)
        g_0, g_1 = g_1, g_0

    result = {"g": download(g_0, compute_backend)}
    if not thermal:
        result["phi"] = download(phi, compute_backend)
    return result


def flow_omega(compute_backend, precision_policy, omega):
    # Warp launches a Python float as float32, so the fp64 reference needs an explicit cast
    if compute_backend == ComputeBackend.WARP:
        return precision_policy.compute_precision.wp_dtype(omega)
    return omega


def forced_flow_case(compute_backend, precision_policy=PrecisionPolicy.FP64FP64, per_call=False, device_list=None):
    """Flow in a closed box driven by a spatially varying body force, returning f."""
    grid = init_grid(compute_backend, precision_policy, device_list)
    inlet, outlet, walls = boundary_indices(SHAPE)
    all_faces = [walls[i] + inlet[i] + outlet[i] for i in range(3)]
    rng = np.random.default_rng(11)
    force_np = 1e-4 * rng.standard_normal((3, *SHAPE))
    stepper = IncompressibleNavierStokesStepper(
        grid=grid,
        boundary_conditions=[HalfwayBounceBackBC(indices=all_faces)],
        collision_type="BGK",
        force_vector=np.zeros(3) if per_call else force_np,
    )
    force = upload(grid, compute_backend, force_np, precision_policy) if per_call else None
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    omega = flow_omega(compute_backend, precision_policy, 1.4)
    for step in range(NUM_STEPS):
        if per_call:
            f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, step, force_vector=force)
        else:
            f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, step)
        f_0, f_1 = f_1, f_0
    return {"f": download(f_0, compute_backend)}


def coupled_convection_case(compute_backend, precision_policy=PrecisionPolicy.FP64FP64, device_list=None):
    """Differentially heated box: two-way coupled flow and temperature, returning f, g, phi and u."""
    grid = init_grid(compute_backend, precision_policy, device_list)
    thermal_velocity_set = xlb.velocity_set.D3Q7(precision_policy=precision_policy, compute_backend=compute_backend)
    hot, cold, walls = boundary_indices(SHAPE)
    all_faces = [walls[i] + hot[i] + cold[i] for i in range(3)]
    flow_stepper = IncompressibleNavierStokesStepper(
        grid=grid, boundary_conditions=[HalfwayBounceBackBC(indices=all_faces)], collision_type="BGK", force_vector=np.zeros(3)
    )
    thermal_bcs = [
        ScalarDirichletBC(value=1.0, indices=hot),
        ScalarDirichletBC(value=0.0, indices=cold),
        ScalarNeumannBC(flux=0.0, indices=walls),
    ]
    thermal_stepper = ScalarTransportStepper(grid=grid, boundary_conditions=thermal_bcs, velocity_set=thermal_velocity_set)
    flow = FlowModule(flow_stepper, omega=1.4)
    thermal = ScalarModule(thermal_stepper, omega=1.2, phi_init=0.5)
    solver = CoupledSolver(
        modules=[flow, thermal],
        couplings=[AdvectionCoupling(flow, thermal), BoussinesqCoupling(thermal, flow, buoyancy=(0.0, 0.0, 2e-3), reference_value=0.5)],
    )
    solver.run(NUM_STEPS)
    return {
        "f": download(flow.f_0, compute_backend),
        "g": download(thermal.g_0, compute_backend),
        "phi": download(thermal.phi, compute_backend),
        "u": download(thermal.u, compute_backend),
    }


CASES = {
    "bgk_dirichlet_source": (scalar_case, {}),
    "bgk_dirichlet_other_value": (scalar_case, {"inlet_value": 2.0}),
    "trt_reaction_neumann": (scalar_case, {"collision_type": "TRT", "reaction": True, "wall_flux": 1e-3}),
    "trt_reaction_neumann_fp32": (
        scalar_case,
        {"precision_policy": PrecisionPolicy.FP32FP32, "collision_type": "TRT", "reaction": True, "wall_flux": 1e-3},
    ),
    "outflow_zero_gradient": (scalar_case, {"outflow_u_conv": 0.0}),
    "outflow_convective": (scalar_case, {"outflow_u_conv": 0.05}),
    "thermal_stepper": (scalar_case, {"thermal": True}),
    "nse_force_field": (forced_flow_case, {}),
    "nse_force_per_call": (forced_flow_case, {"per_call": True}),
    "coupled_convection": (coupled_convection_case, {}),
}


@pytest.fixture(scope="module")
def warp_references():
    return {name: case(ComputeBackend.WARP, **kwargs) for name, (case, kwargs) in CASES.items()}


@pytest.mark.parametrize("name", list(CASES))
def test_neon_matches_warp(name, warp_references):
    case, kwargs = CASES[name]
    result = case(ComputeBackend.NEON, **kwargs)
    tolerance = TOLERANCE[kwargs.get("precision_policy", PrecisionPolicy.FP64FP64)]
    for key, reference in warp_references[name].items():
        assert result[key].shape == reference.shape
        np.testing.assert_allclose(result[key], reference, rtol=0.0, atol=tolerance, err_msg=f"{name}: {key}")


@pytest.mark.parametrize("name", ["trt_reaction_neumann", "outflow_convective", "nse_force_per_call", "coupled_convection"])
def test_neon_two_gpus_matches_warp(name, warp_references):
    """The grid split along z over two GPUs exchanges halos between the partitions."""
    if wp.get_cuda_device_count() < 2:
        pytest.skip("needs two CUDA devices")
    case, kwargs = CASES[name]
    result = case(ComputeBackend.NEON, device_list=[0, 1], **kwargs)
    for key, reference in warp_references[name].items():
        np.testing.assert_allclose(result[key], reference, rtol=0.0, atol=TOLERANCE[PrecisionPolicy.FP64FP64], err_msg=f"{name}: {key}")


def test_neon_scalar_stepper_rejects_2d():
    grid = init_grid(ComputeBackend.NEON, PrecisionPolicy.FP64FP64)
    velocity_set = xlb.velocity_set.D2Q5(precision_policy=PrecisionPolicy.FP64FP64, compute_backend=ComputeBackend.NEON)
    with pytest.raises(NotImplementedError):
        ScalarTransportStepper(grid=grid, velocity_set=velocity_set)
