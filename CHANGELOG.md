# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Scalar transport (advection-diffusion-reaction), the thermal stepper and the multiphysics coupling layer (`xlb.multiphysics`), merged from Autodesk `dev/thermal`
- NEON (Carbon) backend for the thermal features in 3D: `ScalarTransportStepper` and `ThermalStepper` as fused Carbon skeletons, the forced Navier-Stokes step with a per-node force field, the scalar boundary conditions, `LinearEquilibrium`, `ZeroMoment`, `BoussinesqForce`, `ForceCorrectedVelocity` and the coupled solver
- `NeonGrid.field_from_numpy` to upload a host array (or broadcast a vector) into a Carbon field
- NEON-versus-Warp tests of the thermal and multiphysics features, including a two-GPU variant
- `examples/thermal/rayleigh_benard_3d.py`: Rayleigh-Benard convection in a 3D box on JAX, Warp and NEON (one or more GPUs), with wall and volume Nusselt numbers, KBC/TRT options for turbulent runs and an optional PyVista volume rendering of the plumes

### Changed
- `examples/thermal/flow_past_sphere_thermal_3d.py` runs on NEON and gives its adiabatic walls the streamwise domain edges, which previously had no boundary condition
- `tests/backends/test_neon_backend.py` targets Carbon instead of the retired `neon` package

## [0.3.2] - 2026-11-10

### Added
- Multi-resolution grid refinement and Neon backend support (#159)
- Differentiable LBM example for inverse problem solving with JAX (#156)

### Changed
- Upgraded Warp dependency to 1.19 (#168)
- PyPI builds omit the `[neon]` extra (direct-URL `neon_gpu` requirement); Neon remains available from source/git installs

### Removed
- Deprecated functions (#154)

## [0.2.1] - 2024-12-05

### Fixed
- mkdocs is now configured correctly for the new project structure
- JAX installation is now handled correctly for different configurations (CPU, CUDA, TPU)
- Fixed a couple of bugs in 2D regularied_bc and kbc (Warp) that emerged after merging 2d and 3d kernels

### Added

- Added abstraction layer for boundary condition efficient encoding/decoding of auxiliary data
- Added the capability to add profiles to boundary conditions
- Added prepare_fields method to the Stepper class to allow for more automatic preparation of fields

## [0.2.0] - 2024-10-22

### Added
- XLB is now installable via pip
- Complete rewrite of the codebase for better modularity and extensibility based on "Operators" design pattern
- Added NVIDIA's Warp backend for state-of-the-art performance