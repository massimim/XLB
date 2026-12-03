"""
Multi-resolution macroscopic moment computation for the Neon backend.
"""

from functools import partial
import jax.numpy as jnp
from jax import jit
import warp as wp
from typing import Any

from xlb.compute_backend import ComputeBackend
from xlb.operator.operator import Operator
from xlb.operator.macroscopic import Macroscopic, ZeroMoment, FirstMoment
from xlb.cell_type import BC_SOLID


class MultiresMacroscopic(Macroscopic):
    """Compute density and velocity on a multi-resolution grid (Neon only).

    Iterates over all grid levels, computing zero-th and first moments of
    the distribution function.  Solid voxels and voxels that have child
    refinement (halo cells) are set to zero.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.compute_backend in [ComputeBackend.JAX, ComputeBackend.WARP]:
            raise NotImplementedError(f"Operator {self.__class__.__name__} not supported in {self.compute_backend} backend.")

    def _construct_neon(self):
        import carbon

        # Redefine the zero and first moment operators for the neon backend
        # This is because the neon backend relies on the warp functionals for its operations.
        self.zero_moment = ZeroMoment(compute_backend=ComputeBackend.WARP)
        self.first_moment = FirstMoment(compute_backend=ComputeBackend.WARP)
        _f_vec = wp.types.vector(length=self.velocity_set.q, dtype=self.compute_dtype)
        functional, _ = self._construct_warp()

        _d = self.velocity_set.d

        @carbon.kernel(name="macroscopic")
        def container(loader: carbon.Loader, level: int, f_field: Any, bc_mask: Any, rho_field: Any, u_fild: Any):
            loader.set_grid(f_field.get_grid(), level=level)
            rho = loader.write(rho_field)
            u = loader.write(u_fild)
            f = loader.read(f_field)
            bc_mask_pn = loader.read(bc_mask)

            @loader.compute
            def macroscopic_cl(gIdx: Any):
                _f = _f_vec()
                _boundary_id = bc_mask_pn.read(gIdx, 0)

                for l in range(self.velocity_set.q):
                    _f[l] = self.compute_dtype(f.read(gIdx, l))

                _rho, _u = functional(_f)

                if _boundary_id == wp.uint8(BC_SOLID) or f.has_child(gIdx):
                    _rho = self.compute_dtype(0.0)
                    for d in range(_d):
                        _u[d] = self.compute_dtype(0.0)

                rho.write(gIdx, 0, self.store_dtype(_rho))
                for d in range(_d):
                    u.write(gIdx, d, self.store_dtype(_u[d]))

        return functional, container

    @Operator.register_backend(ComputeBackend.NEON)
    def neon_implementation(self, f, bc_mask, rho, u, streamId=0):
        grid = f.get_grid()
        for level in range(grid.num_levels):
            with self.neon_container(level, f, bc_mask, rho, u) as c:
                c.run(streamId)
        return rho, u
