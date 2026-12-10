"""
Physical fluid velocity of a forced flow, for coupling to other solvers.

The populations stored by :class:`~xlb.operator.stepper.IncompressibleNavierStokesStepper`
are post-collision: with a body force, their first moment already contains the whole
velocity increment of the step. The velocity that advects a scalar (or enters any other
coupled physics) is the mid-step one, half an increment behind.
"""

from functools import partial
import jax.numpy as jnp
from jax import jit
import warp as wp
from typing import Any

from xlb.compute_backend import ComputeBackend
from xlb.operator import Operator


class ForceCorrectedVelocity(Operator):
    r"""Remove half of the body force from the velocity of the post-collision populations.

    With the exact-difference forcing of :class:`~xlb.operator.force.ExactDifference` the
    collision adds the velocity increment :math:`\mathbf{F}` to the populations, so the
    velocity :math:`\mathbf{u}` returned by :class:`~xlb.operator.macroscopic.Macroscopic`
    on the stored populations is :math:`\mathbf{u}^* + \mathbf{F}/2`, with
    :math:`\mathbf{u}^*` the physical velocity (second-order accurate, Kupershtokh 2004).
    This operator returns

    .. math::

        \mathbf{u}^* = \mathbf{u} - \tfrac{1}{2}\,\mathbf{F}.

    Handing :math:`\mathbf{u}` instead of :math:`\mathbf{u}^*` to a
    :class:`~xlb.operator.stepper.ThermalStepper` advects the scalar with a spurious
    :math:`\mathbf{F}/2`: in a fluid at rest under a Boussinesq force (e.g. the conductive
    state of Rayleigh-Benard convection) the temperature drifts along the force and the
    Nusselt number departs from 1.

    Notes
    -----
    ``force`` is the force passed to the flow stepper for the step that produced the
    populations, i.e. it must be evaluated *before* it is updated from the new scalar. On
    JAX it is a ``(d, *grid)`` array or a uniform vector of length ``d`` and a new array is
    returned; on Warp it is a field of cardinality ``d`` and ``u`` is corrected in place.
    """

    @Operator.register_backend(ComputeBackend.JAX)
    @partial(jit, static_argnums=(0,))
    def jax_implementation(self, u, force):
        force = jnp.asarray(force, dtype=self.compute_dtype)
        if force.ndim == 1:
            force = force.reshape((-1,) + (1,) * (u.ndim - 1))
        u = self.precision_policy.cast_to_compute_jax(u) - 0.5 * force
        return self.precision_policy.cast_to_store_jax(u)

    def _construct_warp(self):
        _d = self.velocity_set.d
        _half = self.compute_dtype(0.5)

        @wp.func
        def functional(u: Any, force: Any):
            return u - _half * force

        @wp.kernel
        def kernel(
            u: wp.array4d(dtype=Any),
            force: wp.array4d(dtype=Any),
        ):
            i, j, k = wp.tid()
            for d in range(_d):
                u[d, i, j, k] = self.store_dtype(functional(self.compute_dtype(u[d, i, j, k]), self.compute_dtype(force[d, i, j, k])))

        return functional, kernel

    @Operator.register_backend(ComputeBackend.WARP)
    def warp_implementation(self, u, force):
        wp.launch(
            self.warp_kernel,
            inputs=[u, force],
            dim=u.shape[1:],
            device=u.device,
        )
        return u

    def _construct_neon(self):
        import carbon

        functional, _ = self._construct_warp()
        _d = self.velocity_set.d

        @carbon.kernel(name="force_corrected_velocity")
        def container(loader: carbon.Loader, u_field: Any, force_field: Any):
            loader.set_grid(u_field.get_grid())
            u = loader.read_write(u_field)
            force = loader.read(force_field)

            @loader.compute
            def force_corrected_velocity_cl(index: Any):
                for d in range(_d):
                    _u = functional(self.compute_dtype(u.read(index, d)), self.compute_dtype(force.read(index, d)))
                    u.write(index, d, self.store_dtype(_u))

        return functional, container

    @Operator.register_backend(ComputeBackend.NEON)
    def neon_implementation(self, u, force):
        self._neon_kernel(u, force).run(0)
        return u
