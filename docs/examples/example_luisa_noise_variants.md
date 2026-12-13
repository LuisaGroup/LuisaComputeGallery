# example_luisa_noise_variants

Samples 25 procedural noise modes in two and three dimensions using the LuisaCompute C++ DSL.

| | |
|---|---|
| Group | compute |
| Sources | `src/compute/luisa_kernels/noise_gallery.cpp` and `include/luisa_kernels/noise*.h` |
| Backends | cuda, fallback |
| Build | `xmake build example_luisa_noise_variants` |
| Run | `example_luisa_noise_variants cuda --headless --output-dir out` |

The sample set covers Perlin, Simplex and Value, nine Worley distance modes, nine fractal modes, two curl fields and two domain warps. The kernel writes pairs of float32 values in row-major order to `noise-variants.bin`, with one 192 × 192 image per mode. Each pair contains a 2D sample and a 3D sample at z = 0.375. Curl panels show vector magnitude.

![25 noise modes sampled on CUDA](../images/luisa-noise-25.jpg)
