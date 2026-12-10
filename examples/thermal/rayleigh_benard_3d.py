"""
Rayleigh-Benard convection in a 3D box (two-way thermal-flow coupling).

A fluid layer between a hot floor (T = 1) and a cold lid (T = 0) in a closed box with
insulated, no-slip side walls; gravity points down (-z). Below the critical Rayleigh number
heat crosses the layer by conduction alone and the Nusselt number is 1. Above it, the
conduction state is unstable and the warm fluid rises in convection rolls, which carry more
heat. With the defaults (Ra = 1e4, Pr = 0.71, a 64 x 64 x 32 box) the rolls appear within
10k steps and Nu settles at about 2.1-2.2, in line with the reference value for this Ra;
at --rayleigh 1000 the layer stays conductive and Nu = 1.

This is the 3D counterpart of examples/tutorials/07_rayleighbenard.ipynb, built from the
same multiphysics blocks:

  - a FlowModule (D3Q19) and a ScalarModule (D3Q7, cs^2 = 1/4), each with its own
    boundary conditions;
  - an AdvectionCoupling, which hands the physical flow velocity to the temperature;
  - a BoussinesqCoupling, which turns the temperature into the buoyancy force of the next
    flow step, F = b * (T - T_ref) with b = g * beta pointing up.

The parameters follow the free-fall scaling of xlb.physics.thermal.natural_convection: the
layer height H (in cells between the halfway walls) and the free-fall velocity
U_ff = sqrt(g beta dT H) fix the lattice viscosity, diffusivity and buoyancy for a given
Rayleigh and Prandtl number.

The Nusselt number is measured from the volume-averaged convective flux,
Nu = 1 + H <u_z T> / (alpha dT), and from the temperature gradient on the floor and on the
lid (xlb.physics.thermal.wall_nusselt). The wall estimates read a few percent low: a
boundary node has one boundary condition for all its missing directions, so the floor and
lid nodes on the box edges also hold the side wall at their temperature along one row
(giving those edges to the insulated walls instead is worse, as it insulates the plate
edges). The error shrinks with the width of the plates; it is 5% in the conduction state
of the default box, against 0.01% for the volume estimate.

Pass --volume-render to also save a PyVista volume rendering of the plumes at every report
(rayleigh_benard_3d_plumes_<step>.png): the temperature itself in the colormap of the slices
(nipy_spectral), clear at the bulk temperature and translucent towards the cold lid and the
hot floor. --volume-render anomaly renders the temperature minus its mean at each height
instead, which suits the laminar defaults.

Turbulent convection needs a low viscosity, hence the KBC collision (on D3Q27) for the flow
and TRT for the temperature. On one 16 GB GPU with NEON, this run turns turbulent after about
15k steps and settles at Nu = 16-17, taking about 10 minutes for 40k steps:

    python rayleigh_benard_3d.py --backend neon --rayleigh 1e7 --height 128 \
        --flow-collision KBC --thermal-collision TRT --steps 40001 --interval 5000 --volume-render

Runs on JAX, Warp and NEON (pass --devices 0 1 to split the box over two GPUs on NEON).
Every domain face carries a boundary condition, which NEON requires.
"""

import argparse

import numpy as np
import pyvista as pv
from matplotlib import colormaps
from matplotlib.colors import ListedColormap
import warp as wp

import xlb
import xlb.velocity_set
from xlb.compute_backend import ComputeBackend
from xlb.precision_policy import PrecisionPolicy
from xlb.grid import grid_factory
from xlb.operator.stepper import IncompressibleNavierStokesStepper, ScalarTransportStepper
from xlb.operator.boundary_condition import HalfwayBounceBackBC, ScalarDirichletBC, ScalarNeumannBC
from xlb.multiphysics import FlowModule, ScalarModule, AdvectionCoupling, BoussinesqCoupling, CoupledSolver
from xlb.physics.thermal import natural_convection, wall_nusselt
from xlb.utils import save_fields_vtk, save_image


class RayleighBenard3D:
    def __init__(
        self,
        rayleigh,
        prandtl,
        grid_shape,
        free_fall_velocity=0.1,
        perturbation=1e-2,
        compute_backend=ComputeBackend.JAX,
        precision_policy=PrecisionPolicy.FP32FP32,
        device_list=None,
        flow_collision="BGK",
        thermal_collision="BGK",
        volume_render=None,
    ):
        self.flow_collision = flow_collision
        self.thermal_collision = thermal_collision
        self.volume_render = volume_render
        # KBC decomposes the populations on the 27-velocity lattice in 3D
        flow_lattice = xlb.velocity_set.D3Q27 if flow_collision == "KBC" else xlb.velocity_set.D3Q19
        self.flow_velocity_set = flow_lattice(precision_policy=precision_policy, compute_backend=compute_backend)
        xlb.init(
            velocity_set=self.flow_velocity_set,
            default_backend=compute_backend,
            default_precision_policy=precision_policy,
        )
        # The minimal 3D scalar stencil: seven velocities, cs^2 = 1/4
        self.thermal_velocity_set = xlb.velocity_set.D3Q7(precision_policy=precision_policy, compute_backend=compute_backend)

        self.grid_shape = grid_shape
        self.compute_backend = compute_backend
        self.rayleigh = rayleigh
        self.t_hot, self.t_cold = 1.0, 0.0
        self.t_ref = 0.5 * (self.t_hot + self.t_cold)

        # Halfway walls sit half a cell outside the first and last nodes, so the layer is nz cells high
        self.height = grid_shape[2]
        self.parameters = natural_convection(rayleigh, prandtl, self.height, free_fall_velocity)
        self.omega_flow = self.parameters.omega_flow
        self.omega_thermal = self.parameters.omega_thermal(self.thermal_velocity_set)
        self.buoyancy = np.array([0.0, 0.0, self.parameters.buoyancy])

        print(f"Domain: {grid_shape}, layer height H = {self.height}")
        print(f"Ra = {rayleigh:g}, Pr = {prandtl:g}, U_ff = {free_fall_velocity:g}")
        print(f"omega_flow = {self.omega_flow:.4f}, omega_thermal = {self.omega_thermal:.4f}")

        backend_config = {"device_list": list(device_list)} if compute_backend == ComputeBackend.NEON and device_list else None
        self.grid = grid_factory(grid_shape, compute_backend=compute_backend, backend_config=backend_config)
        self._setup(perturbation)

    def _boundary_indices(self):
        """Floor (z = 0), lid (z = nz - 1) and the side walls, which own neither."""
        nx, ny, nz = self.grid_shape
        x, y, z = np.indices(self.grid_shape).reshape(3, -1)
        floor = z == 0
        lid = z == nz - 1
        sides = ((x == 0) | (x == nx - 1) | (y == 0) | (y == ny - 1)) & ~floor & ~lid

        def as_indices(mask):
            return [x[mask].tolist(), y[mask].tolist(), z[mask].tolist()]

        return as_indices(floor), as_indices(lid), as_indices(sides), as_indices(floor | lid | sides)

    def _initial_temperature(self, perturbation):
        """The conduction profile with a small random perturbation, which seeds the rolls."""
        z = np.arange(self.grid_shape[2]) + 0.5
        conduction = self.t_hot + (self.t_cold - self.t_hot) * z / self.height
        rng = np.random.default_rng(0)
        temperature = np.broadcast_to(conduction, self.grid_shape) + perturbation * (rng.random(self.grid_shape) - 0.5)
        return temperature[np.newaxis]

    def _setup(self, perturbation):
        floor, lid, sides, box = self._boundary_indices()

        # Flow: no-slip everywhere. A zero force_vector selects the forced collision; the force
        # itself comes from the Boussinesq coupling.
        flow_stepper = IncompressibleNavierStokesStepper(
            grid=self.grid,
            boundary_conditions=[HalfwayBounceBackBC(indices=box)],
            collision_type=self.flow_collision,
            force_vector=np.zeros(3),
        )
        self.flow = FlowModule(flow_stepper, omega=self.omega_flow)

        # Temperature: hot floor and cold lid over their full faces, insulated side walls
        thermal_stepper = ScalarTransportStepper(
            grid=self.grid,
            boundary_conditions=[
                ScalarDirichletBC(value=self.t_hot, indices=floor),
                ScalarDirichletBC(value=self.t_cold, indices=lid),
                ScalarNeumannBC(flux=0.0, indices=sides),
            ],
            velocity_set=self.thermal_velocity_set,
            collision_type=self.thermal_collision,
        )
        self.thermal = ScalarModule(thermal_stepper, omega=self.omega_thermal, phi_init=self._initial_temperature(perturbation), name="temperature")

        self.solver = CoupledSolver(
            modules=[self.flow, self.thermal],
            couplings=[
                AdvectionCoupling(self.flow, self.thermal),
                BoussinesqCoupling(self.thermal, self.flow, buoyancy=self.buoyancy, reference_value=self.t_ref),
            ],
        )

    def run(self, num_steps, post_process_interval=2000):
        self.solver.run(num_steps, callback=self.post_process, interval=post_process_interval)

    def fields(self):
        """Advecting velocity and temperature of the last step, as NumPy arrays."""
        u, temperature = self.thermal.u, self.thermal.phi
        if self.compute_backend == ComputeBackend.WARP:
            return u.numpy(), temperature.numpy()[0]
        if self.compute_backend == ComputeBackend.NEON:
            wp.synchronize()
            return u.to_numpy(), temperature.to_numpy()[0]
        return np.asarray(u), np.asarray(temperature)[0]

    def nusselt_numbers(self, u, temperature):
        """Nusselt number on the floor, on the lid, and from the volume-averaged convective flux."""
        delta_t = self.t_hot - self.t_cold
        floor = float(np.mean(wall_nusselt(temperature, "bottom", self.t_hot, delta_t, self.height)))
        lid = -float(np.mean(wall_nusselt(temperature, "top", self.t_cold, delta_t, self.height)))
        volume = 1.0 + self.height * float(np.mean(u[2] * temperature)) / (self.parameters.diffusivity * delta_t)
        return floor, lid, volume

    def post_process(self, step):
        u, temperature = self.fields()
        u_magnitude = np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
        nu_floor, nu_lid, nu_volume = self.nusselt_numbers(u, temperature)

        fields = {"u_x": u[0], "u_y": u[1], "u_z": u[2], "u_magnitude": u_magnitude, "T": temperature}
        save_fields_vtk(fields, timestep=step, prefix="rayleigh_benard_3d")
        # Vertical mid-plane (x-z) and horizontal mid-height plane (x-y) of the temperature
        save_image(temperature[:, self.grid_shape[1] // 2, :], timestep=step, prefix="rayleigh_benard_3d_T_xz")
        save_image(temperature[:, :, self.grid_shape[2] // 2], timestep=step, prefix="rayleigh_benard_3d_T_xy")

        if self.volume_render:
            self.render_plumes(temperature, f"rayleigh_benard_3d_plumes_{step:07d}.png", field=self.volume_render)

        print(f"step {step:>7d}  u_max = {u_magnitude.max():.5f}  Nu floor = {nu_floor:.4f}  lid = {nu_lid:.4f}  volume = {nu_volume:.4f}")

    def render_plumes(self, temperature, filename, field="temperature", window_size=(1600, 1000)):
        """Save a volume rendering of the plumes to *filename* (PNG).

        ``field="temperature"`` renders the temperature itself in the colormap of the
        slices (nipy_spectral): clear at the bulk temperature, translucent blue towards the
        cold lid and red towards the hot floor,
        shaded, over the range of temperatures found away from the plates, which suits
        turbulent runs whose bulk is well mixed. ``field="anomaly"`` renders the
        temperature minus its mean over each horizontal plane, which removes the stable
        stratification of a laminar run and leaves its hot (red) and cold (blue) plumes.
        """
        nx, ny, nz = self.grid_shape
        if field == "temperature":
            # Span the plumes rather than the plates: a turbulent bulk is well mixed and its
            # plumes are only a few percent of the plate difference away from it
            core = temperature[:, :, nz // 10 : nz - nz // 10]
            t_bulk = float(np.median(core))
            limit = max(float(np.percentile(np.abs(core - t_bulk), 99.5)), 1e-6)
            # The colormap of the slices that save_image writes, without its black and grey ends
            cmap = ListedColormap(colormaps["nipy_spectral"](np.linspace(0.08, 0.9, 256)))
            values, clim = temperature, (t_bulk - limit, t_bulk + limit)
            # Clear around the bulk temperature and translucent outside it, so that plumes
            # behind plumes stay visible
            distance = np.abs(np.linspace(-1.0, 1.0, 101))
            opacity = 0.5 * np.clip((distance - 0.12) / 0.8, 0.0, 1.0) ** 1.5
            # Opacity per fraction of the height, so that the look does not depend on resolution
            unit_distance, shade, scalar_bar = nz / 16.0, True, None
        elif field == "anomaly":
            values = temperature - temperature.mean(axis=(0, 1), keepdims=True)
            limit = max(float(np.abs(values).max()), 1e-6)
            clim, cmap = (-limit, limit), "coolwarm"
            opacity = np.abs(np.linspace(-1.0, 1.0, 21)) ** 2
            unit_distance, shade = 2.0, False
            scalar_bar = dict(title="T - mean T at that height", color="black", vertical=False, position_x=0.3, position_y=0.04, width=0.4)
        else:
            raise ValueError(f"Unknown field {field!r}, expected 'temperature' or 'anomaly'")

        # One point per lattice node, at the cell centres of the VTK output of post_process
        volume = pv.ImageData(dimensions=self.grid_shape, origin=(0.5, 0.5, 0.5))
        volume.point_data["T"] = values.ravel(order="F")

        plotter = pv.Plotter(off_screen=True, window_size=window_size)
        plotter.set_background("white")
        actor = plotter.add_volume(
            volume,
            scalars="T",
            cmap=cmap,
            clim=clim,
            opacity=opacity,
            opacity_unit_distance=unit_distance,
            shade=shade,
            show_scalar_bar=scalar_bar is not None,
            scalar_bar_args=scalar_bar or {},
        )
        # Sample the rays finer than one cell, which removes the striping of the default step
        actor.mapper.SetAutoAdjustSampleDistances(False)
        actor.mapper.SetSampleDistance(0.25)
        # The plates, as thin dark slabs
        plate = max(nz / 60.0, 0.5)
        plotter.add_mesh(pv.Box(bounds=(0, nx, 0, ny, -plate, 0)), color="#3b3b3b")
        plotter.add_mesh(pv.Box(bounds=(0, nx, 0, ny, nz, nz + plate)), color="#3b3b3b")
        plotter.camera_position = [(0.25 * nx, -1.6 * ny, 1.15 * nz), (nx / 2, ny / 2, 0.45 * nz), (0, 0, 1)]
        plotter.camera.zoom(0.9)
        plotter.screenshot(filename)
        plotter.close()


if __name__ == "__main__":
    backends = {"jax": ComputeBackend.JAX, "warp": ComputeBackend.WARP, "neon": ComputeBackend.NEON}
    parser = argparse.ArgumentParser(description="Rayleigh-Benard convection in a 3D box")
    parser.add_argument("--backend", choices=sorted(backends), default="warp")
    parser.add_argument("--rayleigh", type=float, default=1e4)
    parser.add_argument("--prandtl", type=float, default=0.71)
    parser.add_argument("--height", type=int, default=32, help="layer height H in cells")
    parser.add_argument("--aspect", type=float, default=2.0, help="width / height of the box, which is aspect*H x aspect*H x H")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--interval", type=int, default=10000)
    parser.add_argument("--fp64", action="store_true", help="FP64 instead of FP32")
    parser.add_argument("--devices", type=int, nargs="+", default=None, help="GPUs of the NEON grid, e.g. 0 1")
    parser.add_argument("--flow-collision", choices=["BGK", "KBC", "SmagorinskyLESBGK"], default="BGK", help="KBC (on D3Q27) for high Ra")
    parser.add_argument("--thermal-collision", choices=["BGK", "TRT"], default="BGK", help="TRT for high Ra")
    parser.add_argument(
        "--volume-render",
        nargs="?",
        const="temperature",
        choices=["temperature", "anomaly"],
        help="also save a PyVista volume rendering of the plumes at every report",
    )
    args = parser.parse_args()

    width = int(round(args.aspect * args.height))
    simulation = RayleighBenard3D(
        rayleigh=args.rayleigh,
        prandtl=args.prandtl,
        grid_shape=(width, width, args.height),
        compute_backend=backends[args.backend],
        precision_policy=PrecisionPolicy.FP64FP64 if args.fp64 else PrecisionPolicy.FP32FP32,
        device_list=args.devices,
        flow_collision=args.flow_collision,
        thermal_collision=args.thermal_collision,
        volume_render=args.volume_render,
    )
    simulation.run(num_steps=args.steps, post_process_interval=args.interval)
