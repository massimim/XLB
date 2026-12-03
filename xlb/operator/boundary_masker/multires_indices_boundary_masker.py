"""
Multi-resolution indices-based boundary masker for the Neon backend.

Creates boundary masks from explicit voxel indices on multi-resolution
grids, computing missing-population masks for each tagged voxel.
"""

from typing import Any
import copy
import numpy as np

import warp as wp

from xlb.operator.operator import Operator
from xlb.velocity_set.velocity_set import VelocitySet
from xlb.precision_policy import PrecisionPolicy
from xlb.compute_backend import ComputeBackend
from xlb.operator.boundary_masker import IndicesBoundaryMasker


class MultiresIndicesBoundaryMasker(IndicesBoundaryMasker):
    """
    Operator for creating a boundary mask using indices of boundary conditions in a multi-resolution setting.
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
        functional_dict, _ = self._construct_warp()
        functional_domain_bounds = functional_dict.get("functional_domain_bounds")
        functional_interior_bc_mask = functional_dict.get("functional_interior_bc_mask")
        functional_interior_missing_mask = functional_dict.get("functional_interior_missing_mask")

        @carbon.kernel(name="IndicesBoundaryMasker_DomainBounds")
        def container_domain_bounds(
            loader: carbon.Loader, wp_bc_indices, wp_id_numbers, wp_is_interior, bc_mask, missing_mask, grid_shape, level: int
        ):
            loader.set_grid(bc_mask.get_grid(), level=level)
            bc_mask_pn = loader.read_write(bc_mask)
            missing_mask_pn = loader.read_write(missing_mask)
            bc_indices = loader.array(wp_bc_indices)
            id_numbers = loader.array(wp_id_numbers)
            is_interior = loader.array(wp_is_interior)

            @loader.compute
            def domain_bounds_kernel(index: Any):
                # apply the functional
                functional_domain_bounds(
                    index,
                    bc_indices,
                    id_numbers,
                    is_interior,
                    bc_mask_pn,
                    missing_mask_pn,
                    grid_shape,
                    level,
                )

        @carbon.kernel(name="IndicesBoundaryMasker_InteriorBcMask")
        def container_interior_bc_mask(loader: carbon.Loader, wp_bc_indices, wp_id_numbers, bc_mask, level: int):
            loader.set_grid(bc_mask.get_grid(), level=level)
            bc_mask_pn = loader.read_write(bc_mask)
            bc_indices = loader.array(wp_bc_indices)
            id_numbers = loader.array(wp_id_numbers)

            @loader.compute
            def interior_bc_mask_kernel(index: Any):
                # apply the functional
                functional_interior_bc_mask(
                    index,
                    bc_indices,
                    id_numbers,
                    bc_mask_pn,
                )

        @carbon.kernel(name="IndicesBoundaryMasker_InteriorMissingMask")
        def container_interior_missing_mask(loader: carbon.Loader, wp_bc_indices, bc_mask, missing_mask, grid_shape, level: int):
            loader.set_grid(bc_mask.get_grid(), level=level)
            bc_mask_pn = loader.read_stencil(bc_mask)
            missing_mask_pn = loader.read_write(missing_mask)
            bc_indices = loader.array(wp_bc_indices)

            @loader.compute
            def interior_missing_mask_kernel(index: Any):
                # apply the functional
                functional_interior_missing_mask(
                    index,
                    bc_indices,
                    bc_mask_pn,
                    missing_mask_pn,
                    grid_shape,
                    level,
                )

        container_dict = {
            "container_domain_bounds": container_domain_bounds,
            "container_interior_bc_mask": container_interior_bc_mask,
            "container_interior_missing_mask": container_interior_missing_mask,
        }

        return functional_dict, container_dict

    @Operator.register_backend(ComputeBackend.NEON)
    def neon_implementation(self, bclist, bc_mask, missing_mask, start_index=None):
        import carbon

        grid = bc_mask.get_grid()
        num_levels = grid.num_levels
        grid_shape_finest = self.helper_masker.get_grid_shape(bc_mask)
        kernels = []
        for level in range(num_levels):
            # Create a copy of the boundary condition list for the current level if the indices at that level are not empty
            bclist_at_level = []
            for bc in bclist:
                if bc.indices is not None and bc.indices[level]:
                    bc_copy = copy.copy(bc)  # shallow copy of the whole object
                    indices = copy.deepcopy(bc.indices[level])  # deep copy only the modified part
                    indices = np.array(indices) * 2**level  # TODO: This is a hack
                    bc_copy.indices = tuple(indices.tolist())  # convert to tuple
                    bclist_at_level.append(bc_copy)

            # If the boundary condition list is empty, skip to the next level
            if not bclist_at_level:
                continue

            # find grid shape at current level
            # TODO: this is a hack. Should be corrected in the helper function when getting neon global indices
            grid_shape_at_level = tuple([shape // 2**level for shape in grid_shape_finest])
            grid_shape_finest_warp = wp.vec3i(*grid_shape_finest)

            # find interior boundary conditions
            bc_interior = self._find_bclist_interior(bclist_at_level, grid_shape_at_level)

            # Prepare the first kernel inputs for all items in boundary condition list
            wp_bc_indices, wp_id_numbers, wp_is_interior = self._prepare_kernel_inputs(bclist_at_level, grid_shape_at_level)

            kernels.append(
                self.neon_container["container_domain_bounds"](
                    wp_bc_indices,
                    wp_id_numbers,
                    wp_is_interior,
                    bc_mask,
                    missing_mask,
                    grid_shape_finest_warp,
                    level,
                )
            )

            # If there are no interior boundary conditions, skip the rest of the processing for this level
            if not bc_interior:
                continue

            # Prepare the second and third kernel inputs for only a subset of boundary conditions associated with the interior
            # Note 1: launching order of the following kernels are important here!
            # Note 2: Due to race conditioning, the two kernels cannot be fused together.
            wp_bc_indices, wp_id_numbers, _ = self._prepare_kernel_inputs(bc_interior, grid_shape_at_level)
            kernels.append(
                self.neon_container["container_interior_missing_mask"](wp_bc_indices, bc_mask, missing_mask, grid_shape_finest_warp, level)
            )
            kernels.append(self.neon_container["container_interior_bc_mask"](wp_bc_indices, wp_id_numbers, bc_mask, level))

        if kernels:
            skeleton = carbon.Skeleton(grid.system)
            skeleton.sequence("MultiresIndicesBoundaryMasker", kernels)
            skeleton.run()
            skeleton.delete()
            for kernel in kernels:
                kernel.delete()

        return bc_mask, missing_mask
