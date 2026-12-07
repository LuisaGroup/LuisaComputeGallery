# `.dsgk` — the optional GDeflate sidecar for `example_qwen`

`data/<model>.dsgk` is an **optional accelerator** that sits beside the GGUF. It
never replaces, rewrites or shadows the GGUF: the checkpoint stays the single
source of truth, every other consumer of `data/*.gguf` keeps working, and the
loader falls back to reading the GGUF directly whenever the sidecar is absent,
stale or unsupported.

Implementation: `src/qwen/qwen/ds_sidecar.{h,cpp}` (container + validation) and
`src/qwen/qwen/weights.cpp` (Path C of the upload pipeline).

## When it helps

The sidecar stores the tensors whose GGUF byte layout **is** their device byte
layout (the BF16 matrices and the F32-stored tensors — what the upload pipeline
calls *Path A*). Those are ≈7.8 GiB of a BF16 checkpoint. Compressed reads pay off
only when the medium (or the NVMe→PCIe path) is the bottleneck; on DirectStorage
the GPU decompressor also removes DRAM write bandwidth from the load.

Whether it stays enabled is a **measurement**, not an assumption:
`--ds-sidecar auto` (the default) uses the file when it exists and a previous run
recorded a win; `opt_plan/10-memory-optimization.md` §4 records the gate (on DX a
GDeflate sidecar has to beat Path A by ≥ 15 % cold-cache load time, on VK/CUDA it
must at least not regress). On a machine where the direct-storage layer is
degraded (as on the drafting machine) the finding is recorded as "off".

## Container format (little-endian)

| part | fields |
|---|---|
| header | `'D','S','G','K'`, `u32 version` (= 1), `u32 codec` (= 1, GDeflate), `u64 uncompressed_total`, `u32 tensor_count`, `u32 reserved` |
| tensor × N | `u32 ordinal` (index in the GGUF tensor table), `u64 gguf_offset` (absolute payload offset), `u64 uncompressed_bytes`, `u32 chunk_count` |
| chunk × M | `u64 dst_offset` (byte offset inside the destination tensor), `u32 uncompressed_bytes`, `u64 compressed_offset` (byte offset inside this file), `u32 compressed_bytes` |
| payload | the concatenated compressed containers, one per chunk |

Why one container per **chunk** and not per tensor: a GDeflate container is
self-describing (8-byte header + tile offset table + 64 KiB tiles) and cannot be
sliced, while one container per tensor would exceed the DirectStorage staging cap
for the big matrices. The chunk table is required to tile `[0, uncompressed_bytes)`
exactly and in order, so a corrupted table is rejected before any request is
issued.

## Validation (fail closed)

`QwenDsSidecar::open()` checks magic, version, codec, the tensor/chunk table
bounds and the tiling invariant. `validate_against(reader, refs)` then compares
every entry with the open `GgufReader` — ordinal in range, **payload offset and
uncompressed size equal to the GGUF tensor's** — so a sidecar built from another
checkpoint (or from an older revision of the same one) is `invalid_argument`,
never a silent raw read.

## Building one

```bash
# The compressor is the extension's own GDeflate codec, so the wire format is
# exactly what the loader's decoder expects.
example_qwen --backend dx --model data/Qwen3.5-4B-BF16.gguf --pack-ds
# writes data/Qwen3.5-4B-BF16.dsgk and exits 0
```

A backend without a GDeflate codec (`DStorageExt::query_capabilities().
supported_compressions` missing the bit) fails with `unsupported` instead of
writing an unusable file.

## Using one

```bash
example_qwen --backend dx --model data/Qwen3.5-4B-BF16.gguf --ds-sidecar auto
example_qwen --backend dx --model data/Qwen3.5-4B-BF16.gguf --ds-sidecar on   # require it
example_qwen --backend dx --model data/Qwen3.5-4B-BF16.gguf --ds-sidecar off  # ignore it
example_qwen ... --ds-chunk 33554432   # direct-path/sidecar chunk size (bytes)
example_qwen ... --memory-report       # prints the upload-path split
```

`auto` (the default) uses the sidecar when the file exists and validates; `on`
additionally fails the load when it is missing; `off` never looks for it.

## Test

`tests/unit/qwen/test_qwen_ds_sidecar.cpp` (host-only, no device): round-trips a
synthetic three-tensor GGUF through the container with a trivial codec, verifies
the chunk bytes against the GGUF payload, and rejects a bad magic, an unknown
version, an unknown codec, a truncated header and a half file.
