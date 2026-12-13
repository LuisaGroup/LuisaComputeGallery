#pragma once
// 统一 volume 的块拓扑：一层 8³ 块 + 扁平页表，Dilate 和 Prune（docs/volume.md 第 3、6、7 节）。
//
// 全部用 LuisaCompute DSL 写，同一份代码跑 CUDA 和 CPU（LC 的 fallback）后端。
// 改拓扑的流程借自动态 NanoVDB 的 tools/cuda/TopologyBuilder.cuh（只借算法，没有移植代码）：
// 先标记，再用前缀和把标记压成列表，最后按列表建新拓扑，新旧两份同时在显存里。
//
// 和规格的差异（第一版）：
// - 页表有两种：扁平（页表覆盖的块范围由构造参数给定，Dilate 受它限制）和哈希（hashed = true，不限范围，
//   开放寻址 + 线性探测，见 volume_hash.h）。读取、采样、diffuse、advect、散度两种页表共用同一份 kernel。
//   哈希页表第一版每次改拓扑后在主机侧重建（规格第 7 节），GPU 只读；Dilate 用"候选 → 排序 → 去重"流程，
//   新块的槽位顺序和扁平页表一样（按 z、y、x 升序追加）。
// - 槽位始终连续 [0, n)：Dilate 把新块追加在末尾（按页表下标升序），Prune 把留下的块按原顺序挤紧。
//   没有空闲槽位链表。这样 GPU 和 CPU 上的结果连槽位顺序都一样。
// - Dilate 的标记是"每个页表格子查自己周围 r 块内有没有活跃块"，不用原子操作，代价随页表大小线性增长。

#include <cstdint>
#include <memory>
#include <vector>

#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "luisa_kernels/volume_parallel.h"

namespace luisa_kernels {

class BlockVolume {
public:
    static constexpr uint32_t block_size = 8u;
    static constexpr uint32_t block_voxels = 512u;   // 块内线性偏移 = x + 8 * (y + 8 * z)

    // page_lo：页表覆盖的第一个块坐标；page_dim：页表三个轴上的块数（x 最快）。
    // backgrounds：每个标量通道的背景值（float3 属性占三个通道）。
    // hashed 为 true 时 page_lo / page_dim 不用（可以传任意值），块坐标不受范围限制。
    BlockVolume(luisa::compute::Device &device, ParallelPrimitives &primitives,
                const int32_t page_lo[3], const uint32_t page_dim[3], std::vector<float> backgrounds,
                bool hashed = false);
    ~BlockVolume();
    BlockVolume(const BlockVolume &) = delete;
    BlockVolume &operator=(const BlockVolume &) = delete;

    // coords：3 * n 个块坐标（x, y, z 交错）；channels[c]：n * 512 个值，按"槽位 × 512 + 块内偏移"。
    // 块必须在页表范围内且不重复。
    void upload(luisa::compute::Stream &stream, const std::vector<int32_t> &coords,
                const std::vector<std::vector<float>> &channels);
    // 只给块坐标：所有通道填背景值（稠密导入的前置步骤，不用在主机上准备 n * 512 个值）。
    void activate(luisa::compute::Stream &stream, const std::vector<int32_t> &coords);
    // 稠密数组导入：每个活跃块里的体素 p 取 src[p.x + ext.x * (p.y + ext.y * p.z)]，p 在 [0, ext) 外取背景值。
    // float4 版取第 component 个分量。数组留在显存里，不经主机。
    void import_dense(luisa::compute::Stream &stream, uint32_t channel, const luisa::compute::Buffer<float> &src,
                      const int32_t extent[3]);
    void import_dense4(luisa::compute::Stream &stream, uint32_t channel,
                       const luisa::compute::Buffer<luisa::float4> &src, uint32_t component, const int32_t extent[3]);
    // import_dense 的逆：每个活跃块里 [0, ext) 内的体素写进 dst[p.x + ext.x * (p.y + ext.y * p.z)]，其余格子不动
    // （调用方先清零）。float4 版只写第 component 个分量，其余分量不动。
    void export_dense(luisa::compute::Stream &stream, uint32_t channel, luisa::compute::Buffer<float> &dst,
                      const int32_t extent[3]);
    void export_dense4(luisa::compute::Stream &stream, uint32_t channel, luisa::compute::Buffer<luisa::float4> &dst,
                       uint32_t component, const int32_t extent[3]);
    // 把 coords（3 * m 个块坐标，可以有重复、可以已在表里）里还没激活的块追加到末尾，填背景值，不动已有块。
    // 返回新增块数。扁平页表时块必须在页表范围内。每个 substep 往新到达的区域（发射源、碰撞体附近）激活块用。
    uint32_t add_blocks(luisa::compute::Stream &stream, const std::vector<int32_t> &coords);
    // 向外扩 voxels 个体素（按块取整成 r = ceil(voxels / 8) 块，立方邻域），新块填背景值。返回新增块数。
    uint32_t dilate(luisa::compute::Stream &stream, uint32_t voxels);
    // 回收所有通道的 512 个值都满足 |v - background| <= tolerance 的块。返回回收块数。
    uint32_t prune(luisa::compute::Stream &stream, float tolerance);

    // ---- 读取语义（规格第 4 节），第一版只有 at = center 的标量通道和缩放变换 ----
    // 包围盒：体素坐标的半开区间 [lo, hi)。不设时读取只看块是否激活。
    void set_bounds(const int32_t lo[3], const int32_t hi[3]);
    void clear_bounds();
    enum class Border : uint32_t { constant = 0u, repeat = 1u, streak = 2u, sdf = 3u };
    void set_border(uint32_t channel, Border border);
    void set_voxel_size(float h);
    // 通道是体素中心（-1，默认）还是某轴的低侧面（0/1/2，规格 3.4 的 at = faces，三个分量各占一个通道）。
    // 面通道在该轴上的有效下标是 [lo, hi]：页表要覆盖 hi 所在的块。
    void set_face_axis(uint32_t channel, int32_t axis);
    // 面通道 faces[0..2]（轴 0、1、2）的散度写进中心通道 out，体素边长取 set_voxel_size（V6）。
    void divergence(luisa::compute::Stream &stream, const uint32_t faces[3], uint32_t out);   // sdf 边界的距离用它换算成世界长度

    // 按坐标读（points：3 * m 个体素坐标）和按索引空间连续坐标三线性采样（体素 ijk 的值在 ijk + 0.5）。
    std::vector<float> read(luisa::compute::Stream &stream, uint32_t channel, const std::vector<int32_t> &points);
    std::vector<float> sample(luisa::compute::Stream &stream, uint32_t channel, const std::vector<float> &points);

    // 验收用的两个 kernel（docs/volume.md 第 10 节，语义同 dlvoxel/ops.hpp）。都先 Dilate 1，再读旧写新，
    // 包围盒外伸出的体素保持原值。
    // diffuse：v = v + (6 邻居平均 - v) * rate。
    void diffuse(luisa::compute::Stream &stream, uint32_t channel, float rate);
    // 逐体素算术（Volume Math），只作用在活跃块：op 0 v*a+b，1 夹在 [min(a,b), max(a,b)]，2 绝对值，3 1-v，
    // 4 v>=a ? 1 : 0，5 |v|^a * sign(v)。
    void map(luisa::compute::Stream &stream, uint32_t channel, uint32_t op, float a, float b);
    // Run a per-voxel register program (see the interpreter in volume_topology.cpp): `reads` = (channel, register) loaded
    // before the program, `writes` = (channel, register) stored after it; registers 0..5 hold x y z i j k.
    void wrangle(luisa::compute::Stream &stream, const std::vector<int32_t> &program, const std::vector<float> &init,
                 const std::vector<std::pair<uint32_t, int32_t>> &reads,
                 const std::vector<std::pair<uint32_t, int32_t>> &writes, const float origin[3], float h);
    // Mean-curvature flow of a signed distance channel, `iterations` explicit steps phi += rate * (laplacian - n.H.n / |grad|^2);
    // `rate` = dt, neighbours outside the active blocks read as the centre value.
    void curvature_flow(luisa::compute::Stream &stream, uint32_t channel, uint32_t iterations, float rate);
    // Reinitialise a signed distance channel from its zero crossing: seed |phi| / |grad phi| next to a sign change,
    // `iterations` Jacobi steps of the first-order Godunov eikonal update elsewhere, sign kept; voxels the surface
    // cannot reach keep their value.
    void renormalize(luisa::compute::Stream &stream, uint32_t channel, uint32_t iterations);
    // Copy `channel` outward: voxels with sdf <= level are known; `steps` times every unknown voxel next to a known
    // one takes the value of the neighbour with the smallest sdf.
    void extrapolate(luisa::compute::Stream &stream, uint32_t channel, uint32_t sdf, float level, uint32_t steps);
    // Connected regions (6 neighbours) of the voxels with value >= level: per voxel the smallest (slot * 512 + voxel + 1)
    // of its region as a float (1e30 = not in a region), slot-major order, n * 512 entries. Fewer than 2^24 voxels.
    std::vector<float> label_regions(luisa::compute::Stream &stream, uint32_t channel, float level);
    // Overwrite the channel with n * 512 host values (slot-major).
    void set_channel(luisa::compute::Stream &stream, uint32_t channel, const std::vector<float> &values);
    // Per block (min, max, sum) of the channel: 3 floats per block in slot order; the caller combines them.
    std::vector<float> reduce_blocks(luisa::compute::Stream &stream, uint32_t channel);
    // Half-open voxel bounds of the union of nonzero scalar fields. Empty if none pass.
    std::vector<int32_t> active_bounds(luisa::compute::Stream &stream, const std::vector<uint32_t> &fields,
                                       float tolerance);
    void reframe(luisa::compute::Stream &stream, const int32_t shift_blocks[3], const int32_t size[3]);
    // Pressure projection by conjugate gradients on the active blocks (p = 0 outside): solves laplacian(p) = div(u) on
    // the face channels, subtracts grad(p) from them and stores p in the center channel `pressure`. Returns the
    // iteration count. The host only combines the per-block dot products.
    // goal >= 0：中心通道 goal 是目标散度（Gas Solver 的 expansion），解 laplacian(p) = div(u) - goal。
    // open_box：Gas Solver 的开放盒边界（稠密 FFT 求解器的奇镜像）：包围盒外的幽灵体素 = -p，压力在盒面上为 0；
    // 盒内未激活的块读 0。默认（false）是整个活跃区外 p = 0。
    uint32_t project_cg(luisa::compute::Stream &stream, const uint32_t faces[3], uint32_t pressure, float tolerance,
                        uint32_t max_iterations, int32_t goal = -1, bool open_box = false);
    // Flow around a collider: voxels with sdf < 0 are solid, the rest of the active blocks is fluid with the background
    // `velocity`; conjugate gradients with zero normal flow on the solid and p = 0 outside the active blocks. Writes the
    // face channels (0 next to solid voxels) and the center channel `pressure`; returns the iteration count.
    uint32_t potential_flow(luisa::compute::Stream &stream, uint32_t sdf, const uint32_t faces[3], uint32_t pressure,
                            const float velocity[3], float tolerance, uint32_t max_iterations);
    // dst = correlation of src with a (2r+1)^3 weight cube (x fastest); reads outside the active blocks give the
    // background. src == dst replaces the channel.
    void convolve(luisa::compute::Stream &stream, uint32_t src, uint32_t dst, const std::vector<float> &weights,
                  uint32_t radius);
    // Median of the (2r+1)^3 neighbourhood, r <= 2; reads outside the active blocks give the background.
    void median(luisa::compute::Stream &stream, uint32_t channel, uint32_t radius);
    // Add 1 to the channel for every point (voxel units, row-major (m, 3)), spread over the 8 surrounding voxel
    // centres with trilinear weights (atomic add). Parts that fall in inactive blocks are dropped.
    void splat(luisa::compute::Stream &stream, uint32_t channel, const std::vector<float> &points);
    // Curl of the face velocity: `out` gets component comp (0 x, 1 y, 2 z) or the length (3).
    void curl(luisa::compute::Stream &stream, const uint32_t faces[3], uint32_t comp, uint32_t out);
    // Voxels whose centre (index + 0.5) lies outside [lo, hi) become 0.
    void clip_box(luisa::compute::Stream &stream, uint32_t channel, const float lo[3], const float hi[3]);
    // One separable filter pass along `axis` with an odd weight list (centre in the middle); reads outside the active
    // blocks give the channel background, so dilate first when the filter should spread.
    void filter(luisa::compute::Stream &stream, uint32_t channel, const std::vector<float> &weights, uint32_t axis);
    // channel = f(a.ca, b.cb) per voxel; ia / ib: for each block of this volume the slot in a / b (-1 = none).
    // op: 0 Add 1 Subtract 2 Multiply 3 Maximum 4 Minimum 5 Replace 6 Keep A 7 SDF Union 8 SDF Intersection
    // 9 SDF Difference 10 Morph (blend). A missing side reads as `missing`; without union_region a block B lacks keeps A.
    void combine(luisa::compute::Stream &stream, uint32_t channel, const BlockVolume &a, uint32_t ca,
                 const BlockVolume &b, uint32_t cb, const std::vector<int32_t> &ia, const std::vector<int32_t> &ib,
                 uint32_t op, float blend, float missing, bool union_region);
    // ---- Gas Solver 的逐体素阶段（docs/volume.md 9.1 第 4 项），公式和稠密求解器共用 gas_kernels.h ----
    // cells = 通道号 (flame, temperature, density, goal divergence)，原地改写，只作用在活跃块里包围盒内的体素。
    // time = (dt, dt / h, lifespan, cooling)，outputs = (temperature amount, heating, expansion, 0)，
    // smoke = (rate, dissipation, start, end)，cop_flame = (cooling 或 -1, heat low, heat high, 0)，expansion_range = (low, high)。
    void gas_burn(luisa::compute::Stream &stream, const uint32_t cells[4], const float time[4], const float outputs[4],
                  const float smoke[4], const float cop_flame[4], const float expansion_range[2]);
    // 把 src（四个通道，同一个体积里）合并进 cells：is_rate 为假取最大值，为真加 dt * src 并夹到 0；第四通道总是相加。
    void gas_source(luisa::compute::Stream &stream, const uint32_t cells[4], const uint32_t src[4], float dt,
                    bool is_rate, uint32_t mask = 15u);
    // y 面通道 v 加上 dt * (buoyancy * T - weight * D)，T / D 取面两侧体素的平均（读到包围盒外按 temperature 通道的
    // border，稠密求解器等价于 streak）。v 的有效下标 y 在 [lo, hi]。
    void gas_buoyancy(luisa::compute::Stream &stream, uint32_t v, uint32_t temperature, uint32_t density, float dt,
                      float buoyancy, float weight);
    // ---- Gas Solver 的碰撞（docs/volume.md 9.1 第 5 项）。sdf 是一个中心通道（< 0 为固体），读到包围盒外按它的
    // border（稠密求解器的夹取等价于 streak）。 ----
    // 固体体素里 cells 的四个通道清零（稠密的 clear_solid_cells）。
    void gas_clear_solids(luisa::compute::Stream &stream, const uint32_t cells[4], uint32_t sdf);
    // 面通道 face（轴 axis）：面两侧任一体素是固体就置 0（稠密的 enforce_stationary_faces）。
    void gas_wall_faces(luisa::compute::Stream &stream, uint32_t face, uint32_t axis, uint32_t sdf);
    // Gas Solver 的 Advect 阶段（稠密 transport_scalars + transport_faces）：flame / temperature / density 和三套面速度
    // 用 RK2（midpoint）或一阶回溯输运，goal divergence 通道不动。回溯越出包围盒的体素标量取 0（面速度按 streak）。
    // dt_over_h = dt / h。读到活跃块外是背景 0，所以调用方要先 Dilate 够一个 CFL 步长。
    void gas_advect(luisa::compute::Stream &stream, const uint32_t cells[4], const uint32_t faces[3], float dt_over_h,
                    bool midpoint);
    // advect：v = sample(位置 - velocity * dt)，velocity 是三个通道（世界单位，体素边长 h）。
    void advect(luisa::compute::Stream &stream, uint32_t channel, const uint32_t velocity[3], float dt);

    // Append a center channel filled with `background` over the active blocks; returns its index. remove_channel shifts
    // the indices of the channels after it.
    uint32_t add_channel(luisa::compute::Stream &stream, float background);
    void remove_channel(uint32_t channel);
    uint32_t block_count() const;
    uint32_t channel_count() const;
    uint32_t page_count() const;   // 扁平页表的格子数；哈希页表的表容量
    bool hashed() const;
    void download(luisa::compute::Stream &stream, std::vector<int32_t> &coords,
                  std::vector<std::vector<float>> &channels, std::vector<int32_t> &page);

private:
    void install(luisa::compute::Stream &stream, const std::vector<int32_t> &coords,
                 const std::vector<std::vector<float>> *channels);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace luisa_kernels
