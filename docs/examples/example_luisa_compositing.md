# example_luisa_compositing

A node-based 2D compositor on LuisaCompute: an operator library, a JSON graph format with a GPU evaluator, a Qt 6 editor and a command line.

| | |
|---|---|
| Group | compositing |
| Sources | `src/compositing/` (`lc-compositing` library in `include/` and `src/`, program in `app/`) |
| Backends | cuda, dx |
| Dependencies | LuisaCompute (with its bundled stb and yyjson); [tinyexr](https://github.com/syoyo/tinyexr) v1.0.12 for OpenEXR, BSD 3-Clause, vendored in `src/compositing/thirdparty/tinyexr/`; Qt 6 Widgets for the editor window only |
| Build | CMake: `cmake --build <build> --target example_luisa_compositing`, with Qt 6 on `CMAKE_PREFIX_PATH` for the editor. Without Qt only the headless program is built. Only the CMake build has been tested; the editor is wired up for CMake only |
| Run | `example_luisa_compositing dx --graph src/compositing/demos/merge_over.json` (editor) |
| Headless | `example_luisa_compositing dx --headless --graph <file.json> --capture <out.png>` |

## Nodes

Images are float RGBA, linear and premultiplied by alpha.

| Category | Nodes |
|---|---|
| Merge | `Merge` (Over, Under, Plus, Minus, Multiply, Screen, Mask) |
| Grade | `Grade` |
| Transform | `Transform`, `STMap`, `NoiseWarp` |
| Roto | `Roto` |
| Blur | `Blur`, `Sharpen`, `Morphology` |
| Copy | `Copy`, `Shuffle` |
| Generate | `Constant`, `CellularPattern`, `FractalNoise` |
| Read/Write | `Read`, `Write` |

## Algorithms and trade-offs

| Node | Algorithm and source | Implementation choices |
|---|---|---|
| `Merge` | Porter and Duff, [Compositing Digital Images](https://doi.org/10.1145/800031.808606), 1984; Screen and Multiply as in [W3C Compositing and Blending](https://www.w3.org/TR/compositing-1/) | Works on premultiplied values. Output size is the larger of the two inputs; outside an input is transparent. `mix` interpolates from the background to the result. |
| `Grade` | Gain, exposure in stops, offset, saturation about Rec. 709 luma ([ITU-R BT.709](https://www.itu.int/rec/R-REC-BT.709)), then gamma | Unpremultiplies first and premultiplies again. Gamma is applied to the magnitude and keeps the sign, so negative values survive. |
| `Transform` | Inverse mapping with bilinear sampling about the image centre | Consecutive same-size transforms are concatenated in double precision into one affine map, so a chain is resampled once. Outside the input is transparent. No mip filtering: strong minification aliases. |
| `STMap` | Lookup through a UV map (red = u, green = v, normalised, top-left origin) | Output takes the size of the map. Bilinear lookup. |
| `NoiseWarp` | Displacement by a two-channel map; Quilez, [Domain Warping](https://iquilezles.org/articles/warp/) | Without a `map` input the kernel evaluates two decorrelated fractal channels itself (Perlin or Simplex) and allocates no map image. Samples clamp to the edge. |
| `Roto` | Analytic ellipse or rectangle with a `smoothstep` falloff | Coordinates are normalised to the output size. No spline shapes. |
| `Blur` | Separable Gaussian, sigma = radius / 2 | One pass per axis, weights normalised, edges clamp. Cost grows linearly with the radius (max 64). |
| `Sharpen` | Unsharp mask: `in + amount * (in - blurred)` | Uses its own Gaussian by default; an optional `blurred` input replaces it with any low-pass image. Alpha is unchanged. |
| `Morphology` | Separable dilation / erosion; Serra, *Image Analysis and Mathematical Morphology*, 1982 | Selects the whole pixel with the largest or smallest alpha, so colour stays with its matte. |
| `Shuffle` | Channel permutation, with Black and White constants | Reads straight (unpremultiplied) colour and premultiplies by the new alpha. |
| `Copy` | One channel of `source` into one channel of `in` | Same straight/premultiplied handling as Shuffle; a copied alpha is clamped to [0, 1]. |
| `Constant` | Solid colour | Colour is given straight and stored premultiplied. |
| `CellularPattern` | Worley, [A Cellular Texture Basis Function](https://doi.org/10.1145/237170.237267), 1996 | One jittered feature point per cell, 3 x 3 search. Euclidean, Manhattan or Chebyshev distance; F1, F2 - F1, F2 and a crater profile; octaves double the cell count. |
| `FractalNoise` | Perlin, [Improving Noise](https://doi.org/10.1145/566654.566636), 2002; simplex noise after Perlin 2001 and Gustavson 2005; curl after [Bridson et al. 2007](https://www.cs.ubc.ca/~rbridson/docs/bridson-siggraph2007-curlnoise.pdf) | Seeded lattice hash with the [lowbias32](https://github.com/skeeto/hash-prospector) finalizer instead of a permutation table. Shape and basis are compile-time kernel variants. |
| `Read` | stb_image for PNG, JPEG, BMP, TGA; tinyexr for OpenEXR | 8 and 16 bit files are sRGB decoded unless set to Raw data; embedded ICC profiles are not applied. EXR: single-part scanline files, layer selection by name. Decoded files are cached on the host. |
| `Write` | PNG (8 or 16 bit) or OpenEXR (float32, ZIP) by extension | PNG is unpremultiplied, clipped and sRGB encoded. `####` in the file name becomes the frame number. Refuses to overwrite a file that a `Read` in the graph uses. |

## Graph format and evaluation

```json
{
  "version": 1,
  "output": "merge",
  "nodes": [
    {"id": "bg", "type": "Read", "position": [0, 0], "params": {"path": "inputs/background.png"}},
    {"id": "fill", "type": "Constant", "position": [230, 0], "params": {"color": [1, 0.4, 0.1], "alpha": 0.5}},
    {"id": "merge", "type": "Merge", "position": [115, 140], "params": {"operation": "Over"},
     "inputs": {"background": "bg", "foreground": "fill"}}
  ]
}
```

Omitted parameters take their defaults and file paths are relative to the JSON file. The evaluator lowers the nodes that the requested output depends on into kernel dispatches in topological order. Intermediate images stay in device memory, and a buffer is reused after its last consumer.

## Editor

![Node editor with the procedural stone graph, the viewport and the property panel](../images/luisa-compositing-editor.jpg)

- Right-click the graph or use **Add** to create a node; `Delete` removes the selected node.
- Drag from an orange output port to an input port to connect; drag a connected input away to disconnect.
- The viewport is a LuisaCompute swapchain embedded in the Qt window and shows the selected node over a checkerboard. Drag to pan, scroll to zoom, double-click to fit. Above 100% it samples nearest.
- Middle-drag pans the graph, scroll zooms it, `F` frames all nodes.

## Demos

All inputs are procedural (`demos/make_inputs.py`). Each graph has a reference image in `demos/reference/`; `--compare` passes at 40 dB PSNR or better.

![Graded sphere over a dusk background](../images/luisa-compositing-merge-over.jpg)

`merge_over.json`: a foreground with alpha is graded and merged Over a background.

![Procedural stone with dark warped veins](../images/luisa-compositing-procedural-stone.jpg)

`procedural_stone.json`: cellular edges are bent by NoiseWarp, multiplied onto FractalNoise and tinted.

![Grid chart with barrel distortion](../images/luisa-compositing-stmap-lens.jpg)

`stmap_lens.json`: a float EXR STMap applies a barrel lens distortion to a grid chart.

![Background plate visible through a soft elliptical matte](../images/luisa-compositing-soft-matte.jpg)

`soft_matte.json`: a Roto ellipse is blurred and copied into the alpha channel of a graded plate.

![Sphere with permuted colour channels over a grid](../images/luisa-compositing-channel-shuffle.jpg)

`channel_shuffle.json`: Shuffle permutes the sphere's RGB, and Copy writes its alpha into the blue channel of the composite.

## Verification

The operators were extracted from DynaLink, which keeps golden outputs for them. `src/compositing/tests/verify_golden.py` runs 95 cases through the JSON graph path and compares float32 output (tolerance 1e-6 for per-pixel operators, 1e-5 for neighbourhood and sampling operators).

- dx, the backend the golden data was produced on: 95 / 95, bit-identical.
- cuda: 93 / 95. The two exceptions are `NoiseWarp` driven by a random-noise map (max relative difference 1.2e-2); the original DynaLink code on cuda produces the same difference, value for value.
