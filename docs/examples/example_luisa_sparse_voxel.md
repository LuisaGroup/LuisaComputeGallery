# example_luisa_sparse_voxel

Exercises a sparse 8 × 8 × 8 BlockVolume on LuisaCompute.

| | |
|---|---|
| Group | compute |
| Sources | `src/compute/luisa_kernels/voxel_gallery.cpp`, `volume_topology.cpp`, `volume_parallel.cpp` |
| Backends | cuda, fallback |
| Build | `xmake build example_luisa_sparse_voxel` |
| Run | `example_luisa_sparse_voxel cuda --headless` |

The headless test exercises flat and hashed page tables, negative-coordinate reads, interpolation, activation, pruning, block reduction, and zero-velocity transport.

| Operator group | Count | Operations |
|---|---:|---|
| Topology and domain | 5 | `activate`, `add_blocks`, `dilate`, `prune`, `reframe` |
| Numeric operations | 9 | `map`, per-voxel program (`wrangle`), `diffuse`, `filter`, `convolve`, `median`, `clip_box`, `combine`, `reduce_blocks` |
| SDF and spatial operations | 7 | `curvature_flow`, `renormalize`, `extrapolate`, `label_regions`, `splat`, `divergence`, `curl` |
| Field transport | 1 | `advect` |

## Algorithm references

- The topology workflow uses marking, compaction, and rebuilding. The reference is [NanoVDB's TopologyBuilder](https://github.com/AcademySoftwareFoundation/openvdb/blob/master/nanovdb/nanovdb/tools/cuda/TopologyBuilder.cuh). Here activation and dilation work on 8³ blocks and commit into a flat or hashed page table. Pruning removes blocks that match their background within a tolerance.
- Filtering, clipping, compositing, connected components, and differential operators have counterparts in the [OpenVDB tools](https://www.openvdb.org/documentation/doxygen/namespaceopenvdb_1_1v14__0_1_1tools.html). Here these operations run on the active block layout. Block reduction returns min, max, and sum per block.
- [OpenVDB LevelSetFilter](https://www.openvdb.org/documentation/doxygen/classopenvdb_1_1v13__2_1_1tools_1_1LevelSetFilter.html) and [FastSweeping](https://www.openvdb.org/documentation/doxygen/FastSweeping_8h.html) describe related SDF methods. This example reinitializes distance with a first-order Godunov update and Jacobi iterations.
- Semi-Lagrangian transport backtraces one step through a velocity field and resamples a scalar channel. See [OpenVDB VolumeAdvection](https://www.openvdb.org/documentation/doxygen/classopenvdb_1_1v13__2_1_1tools_1_1VolumeAdvection.html) for a related sparse transport tool.

The reference image shows an example scalar field's allocated blocks, its domain, and the peak density in each block.

![Sparse block topology, domain and 22 operators](../images/luisa-voxel-22.jpg)

## Operator illustrations

The grid shows twenty core operators. Each panel pairs a schematic input with its result in a two-dimensional slice. A second plate shows block reduction and semi-Lagrangian transport.

![Twenty core sparse voxel operators with paired input and result illustrations](../images/luisa-voxel-core-20.jpg)

![Block reduction and semi-Lagrangian transport illustrations](../images/luisa-voxel-reduce-advect.jpg)
