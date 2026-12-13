# example_dynalink_noise

Samples 25 procedural noise modes in two and three dimensions using the LuisaCompute C++ DSL.

| | |
|---|---|
| Group | compute |
| Sources | `src/compute/dynalink/noise_gallery.cpp` and `include/dynalink/noise*.h` |
| Backends | cuda, fallback |
| Build | `xmake build example_dynalink_noise` |
| Run | `example_dynalink_noise cuda --headless --output-dir out` |

The sample set covers Perlin, Simplex and Value, nine Worley distance modes, nine fractal modes, two curl fields and two domain warps. The kernel writes pairs of float32 values in row-major order to `dynalink-noise.bin`, with one 192 × 192 image per mode. Each pair contains a 2D sample and a 3D sample at z = 0.375. Curl panels show vector magnitude.

![25 noise modes sampled on CUDA](../images/dynalink-noise-25.jpg)
