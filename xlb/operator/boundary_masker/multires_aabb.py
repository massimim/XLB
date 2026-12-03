"""
Multi-resolution AABB mesh-based boundary masker for the Neon backend.
"""

import warp as wp
from typing import Any
from xlb.velocity_set.velocity_set import VelocitySet
from xlb.precision_policy import PrecisionPolicy
from xlb.compute_backend import ComputeBackend
from xlb.operator.boundary_masker import MeshMaskerAABB
from xlb.operator.operator import Operator


class MultiresMeshMaskerAABB(MeshMaskerAABB):
    """
    Operator for creating boundary missing_mask from mesh using Axis-Aligned Bounding Box (AABB) voxelization in multiresolution simulations.

    This implementation uses warp.mesh_query_aabb for efficient mesh-voxel intersection testing,
    providing approximate 1-voxel thick surface detection around the mesh geometry.
    Suitable for scenarios where fast, approximate boundary detection is sufficient.
    TODO@Hesam:
    Right now, we cannot properly mask a mesh file if it lives on any level other than the finest. This issue can be easily solved by adding
           gx = carbon.ops.get_x(cIdx) // 2 ** level
           gy = carbon.ops.get_y(cIdx) // 2 ** level
           gz = carbon.ops.get_z(cIdx) // 2 ** level
    to the "neon_index_to_warp" and subsequently add "level" to the arguments of "index_to_position_neon", "get_pull_index_neon" and
    "is_in_bc_indices_neon". The Carbon Mgrid partition behind "neon_field_hdl" stores its level.
    """

    def __init__(
        self,
        velocity_set: VelocitySet = None,
        precision_policy: PrecisionPolicy = None,
        compute_backend: ComputeBackend = None,
    ):
        # Call super
        super().__init__(velocity_set, precision_policy, compute_backend)
        if self.compute_backend in [ComputeBackend.JAX, ComputeBackend.WARP]:
            raise NotImplementedError(f"Operator {self.__class__.__name__} not supported in {self.compute_backend} backend.")

    def _construct_neon(self):
        import carbon

        # Use the warp functional for the NEON backend
        functional, _ = self._construct_warp()

        @carbon.kernel(name="MeshMaskerAABB")
        def container(
            loader: carbon.Loader,
            mesh_id: Any,
            id_number: Any,
            distances: Any,
            bc_mask: Any,
            missing_mask: Any,
            needs_mesh_distance: Any,
            level: int,
        ):
            loader.set_grid(bc_mask.get_grid(), level=level)
            distances_pn = loader.read_write(distances)
            bc_mask_pn = loader.read_write(bc_mask)
            missing_mask_pn = loader.read_write(missing_mask)

            @loader.compute
            def aabb_kernel(index: Any):
                # apply the functional
                functional(
                    index,
                    mesh_id,
                    id_number,
                    distances_pn,
                    bc_mask_pn,
                    missing_mask_pn,
                    needs_mesh_distance,
                )

        return functional, container

    @Operator.register_backend(ComputeBackend.NEON)
    def neon_implementation(
        self,
        bc,
        distances,
        bc_mask,
        missing_mask,
        stream=0,
    ):
        # Prepare inputs
        mesh_id, bc_id = self._prepare_kernel_inputs(bc, bc_mask)

        grid = bc_mask.get_grid()
        for level in range(grid.num_levels):
            with self.neon_container(mesh_id, bc_id, distances, bc_mask, missing_mask, wp.static(bc.needs_mesh_distance), level) as c:
                c.run(stream)
        return distances, bc_mask, missing_mask
