# example_dynalink_voxel

Exercises DynaLink's sparse 8 × 8 × 8 BlockVolume on LuisaCompute.

| | |
|---|---|
| Group | compute |
| Sources | `src/compute/dynalink/voxel_gallery.cpp`, `volume_topology.cpp`, `volume_parallel.cpp` |
| Backends | cuda, fallback |
| Build | `xmake build example_dynalink_voxel` |
| Run | `example_dynalink_voxel cuda --headless` |

The smoke test exercises flat and hashed page tables, negative-coordinate reads, interpolation, activation and pruning. The implementation exposes 30 operators across topology, numeric processing, SDF, fluids and smoke stages. The reference image shows the allocated blocks and the full domain of the DynaLink Procedural Gas scene, with the peak density of each block shown on the right.

![Smoke block topology, fluid domain and operator index](../images/dynalink-voxel-30.jpg)
