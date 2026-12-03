"""
Multi-resolution quadratic equilibrium operator for the Neon backend.
"""

import warp as wp
from typing import Any
from xlb.compute_backend import ComputeBackend
from xlb.operator.equilibrium import QuadraticEquilibrium
from xlb.operator import Operator


class MultiresQuadraticEquilibrium(QuadraticEquilibrium):
    """Quadratic equilibrium operator for multi-resolution grids (Neon only).

    Computes the second-order Hermite-polynomial equilibrium distribution
    from density and velocity at every active cell on each grid level.
    Cells that have child refinement (halo cells) are zeroed out.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.compute_backend in [ComputeBackend.JAX, ComputeBackend.WARP]:
            raise NotImplementedError(f"Operator {self.__class__.__name__} not supported in {self.compute_backend} backend.")

    def _construct_neon(self):
        import carbon

        # Use the warp functional for the NEON backend
        functional, _ = self._construct_warp()

        # Set local constants TODO: This is a hack and should be fixed with warp update
        _u_vec = wp.types.vector(length=self.velocity_set.d, dtype=self.compute_dtype)

        @carbon.kernel(name="QuadraticEquilibrium")
        def container(loader: carbon.Loader, rho: Any, u: Any, f: Any, level: int):
            loader.set_grid(rho.get_grid(), level=level)
            rho_pn = loader.read(rho)
            u_pn = loader.read(u)
            f_pn = loader.write(f)

            @loader.compute
            def quadratic_equilibrium_cl(index: Any):
                _u = _u_vec()
                for d in range(self.velocity_set.d):
                    _u[d] = self.compute_dtype(u_pn.read(index, d))
                _rho = self.compute_dtype(rho_pn.read(index, 0))
                feq = functional(_rho, _u)

                if f_pn.has_child(index):
                    for l in range(self.velocity_set.q):
                        feq[l] = self.compute_dtype(0.0)
                # Set the output
                for l in range(self.velocity_set.q):
                    f_pn.write(index, l, self.store_dtype(feq[l]))

        return functional, container

    @Operator.register_backend(ComputeBackend.NEON)
    def neon_implementation(self, rho, u, f, stream=0):
        grid = f.get_grid()
        for level in range(grid.num_levels):
            with self.neon_container(rho, u, f, level) as c:
                c.run(stream)
        return f
