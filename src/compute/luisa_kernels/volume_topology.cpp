#include "luisa_kernels/volume_topology.h"

#include <algorithm>
#include <array>
#include <tuple>
#include <stdexcept>
#include <utility>

#include <luisa/luisa-compute.h>

#include "luisa_kernels/gas_kernels.h"
#include "luisa_kernels/volume_hash.h"

namespace luisa_kernels {
namespace lc = luisa::compute;

namespace {
using IntBuffer = lc::Buffer<int32_t>;
using UIntBuffer = lc::Buffer<uint32_t>;
using FloatBuffer = lc::Buffer<float>;
constexpr uint32_t bv = BlockVolume::block_voxels;
constexpr uint32_t max_dispatch = 1u << 30;

// 读取用到的拓扑和边界参数（kernel 的 uniform）。
struct Where {
    const lc::BufferInt &page;
    const lc::Int3 &plo;      // 页表第一个块
    const lc::UInt3 &pdim;    // 页表块数
    const lc::UInt &bounded;  // 有没有包围盒
    const lc::Int3 &blo;
    const lc::Int3 &bhi;
    const lc::UInt &border;
    const lc::Float &h;
    const lc::BufferInt &blocks;   // 哈希页表要靠块表比较键
    const lc::UInt &hash_mask;     // 0 = 扁平页表；否则 = 哈希表容量 - 1（容量是 2 的幂，至少 64）
};

// 和 luisa_kernels::hash_block（volume_hash.h）逐位一致，改一边必须改另一边。
lc::UInt hash_block_dsl(lc::Int3 b) {
    lc::UInt h = lc::cast<uint>(b.x) * 73856093u ^ lc::cast<uint>(b.y) * 19349663u ^ lc::cast<uint>(b.z) * 83492791u;
    h = h ^ (h >> 16u);
    h = h * 0x85ebca6bu;
    h = h ^ (h >> 13u);
    h = h * 0xc2b2ae35u;
    h = h ^ (h >> 16u);
    return h;
}

// 哈希页表查找：线性探测，遇到空位（-1）即不存在。装载率 <= 1/2，所以一定停。
lc::Int find_hashed(const lc::BufferInt &table, const lc::BufferInt &blocks, const lc::UInt &mask,
                    lc::Int3 b) {
    lc::Int result = -1;
    lc::UInt h = hash_block_dsl(b) & mask;
    lc::Bool go = true;
    $while (go) {
        lc::Int s = table.read(h);
        $if (s < 0) {
            go = false;
        } $else {
            lc::UInt o = 3u * lc::cast<uint>(s);
            $if (blocks.read(o) == b.x & blocks.read(o + 1u) == b.y & blocks.read(o + 2u) == b.z) {
                result = s;
                go = false;
            } $else {
                h = (h + 1u) & mask;
            };
        };
    };
    return result;
}

// 块坐标 b 所在的槽位，没有则 -1。扁平页表按下标直取，哈希页表探测。
lc::Int find_slot(const Where &w, lc::Int3 b) {
    lc::Int s = -1;
    $if (w.hash_mask != 0u) {
        s = find_hashed(w.page, w.blocks, w.hash_mask, b);
    } $else {
        lc::Int3 rel = b - w.plo;
        lc::Int3 dim = lc::make_int3(w.pdim);
        $if (lc::all(rel >= 0) & lc::all(rel < dim)) {
            s = w.page.read(rel.x + dim.x * (rel.y + dim.y * rel.z));
        };
    };
    return s;
}

// 调用方（diffuse/advect/divergence）已经知道自己这个体素的槽位和所在块，邻居多半落在同一块里：
// 命中就直接用这个槽位，省掉一次页表/哈希查找；home_slot < 0 表示没有可用的提示，总是落到 find_slot。
// 这个分支本身很便宜（一次整数比较），真正要避开的是 find_slot 里的页表间接寻址（扁平页表是一次散列
// 读取，哈希页表是不定次数的 while 探测）——块内邻居走这条路之后，不再触碰这两种查找。
lc::Int find_slot_near(const Where &w, lc::Int3 b, lc::Int home_slot, lc::Int3 home_block) {
    lc::Int s = -1;
    $if (home_slot >= 0 & lc::all(b == home_block)) {
        s = home_slot;
    } $else {
        s = find_slot(w, b);
    };
    return s;
}

// 规格第 4 节：盒外按 border；盒内（或无盒）块未激活返回背景值；否则返回存储值（sdf 再加距离）。
// axis：-1 = 体素中心；0/1/2 = 该轴的低侧面，这个轴上包围盒高侧多一层有效下标（规格 3.4）。
// home_slot/home_block：调用方自己体素的槽位和块坐标，不知道就传 -1 和任意值（见 find_slot_near）。
lc::Float read_value(const lc::BufferFloat &ch, const Where &w, const lc::Float &bg, const lc::Int &axis,
                     const lc::Int &home_slot, const lc::Int3 &home_block, lc::Int3 p) {
    lc::Float result = bg;
    lc::Int3 hi = w.bhi + lc::make_int3(lc::select(0, 1, axis == 0), lc::select(0, 1, axis == 1),
                                         lc::select(0, 1, axis == 2));
    lc::Float add = 0.f;
    lc::Bool background = false;
    lc::Int3 q = p;
    $if (w.bounded != 0u & (lc::any(p < w.blo) | lc::any(p >= hi))) {
        $if (w.border == 0u) {
            background = true;
        } $elif (w.border == 1u) {
            lc::Int3 ext = w.bhi - w.blo;
            lc::Int3 m = (p - w.blo) % ext;
            m = lc::select(m, m + ext, m < 0);
            q = w.blo + m;
        } $else {
            q = lc::clamp(p, w.blo, hi - 1);
            $if (w.border == 3u) { add = lc::length(lc::make_float3(p - q)) * w.h; };
        };
    };
    $if (!background) {
        lc::Int3 local = q & 7;
        lc::Int s = find_slot_near(w, q >> 3, home_slot, home_block);   // 算术右移 = 向下取整除以 8，负坐标也对
        $if (s >= 0) {
            result = ch.read(lc::cast<uint>(s) * bv + lc::cast<uint>(local.x + 8 * (local.y + 8 * local.z))) + add;
        };
    };
    return result;
}

// 三线性采样，q 是索引空间坐标。插值系数恰为 0 或 1 时取端点值本身，所以落在值的位置上时精确返回（V7）。
// 面 axis 的值在 ijk + 0.5 - 0.5 e_axis。
lc::Float sample_value(const lc::BufferFloat &ch, const Where &w, const lc::Float &bg, const lc::Int &axis,
                       const lc::Int &home_slot, const lc::Int3 &home_block, lc::Float3 q) {
    lc::Float3 c = q - 0.5f + lc::make_float3(lc::select(0.f, 0.5f, axis == 0), lc::select(0.f, 0.5f, axis == 1),
                                              lc::select(0.f, 0.5f, axis == 2));
    lc::Float3 f = lc::floor(c);
    lc::Float3 t = c - f;
    lc::Int3 i = lc::make_int3(f);
    auto lerp = [](const lc::Float &a, const lc::Float &b, const lc::Float &s) {
        return lc::select(lc::select(a + (b - a) * s, b, s == 1.f), a, s == 0.f);
    };
    auto at = [&](int dx, int dy, int dz) {
        return read_value(ch, w, bg, axis, home_slot, home_block, i + lc::make_int3(dx, dy, dz));
    };
    lc::Float x00 = lerp(at(0, 0, 0), at(1, 0, 0), t.x), x10 = lerp(at(0, 1, 0), at(1, 1, 0), t.x);
    lc::Float x01 = lerp(at(0, 0, 1), at(1, 0, 1), t.x), x11 = lerp(at(0, 1, 1), at(1, 1, 1), t.x);
    return lerp(lerp(x00, x10, t.y), lerp(x01, x11, t.y), t.z);
}

// 线程号 → (槽位, 体素坐标)。
lc::Int3 voxel_of(const lc::BufferInt &blocks, const lc::UInt &v) {
    lc::UInt s = v / bv, l = v % bv;
    lc::Int3 b = lc::make_int3(blocks.read(3u * s), blocks.read(3u * s + 1u), blocks.read(3u * s + 2u));
    return b * 8 + lc::make_int3(lc::cast<int>(l & 7u), lc::cast<int>((l >> 3u) & 7u), lc::cast<int>(l >> 6u));
}

lc::Bool inside(const Where &w, const lc::Int3 &p) {
    return w.bounded == 0u | (lc::all(p >= w.blo) & lc::all(p < w.bhi));
}

// 哈希页表的 Dilate：第 i 个候选 = 槽位 i / K 的块加上立方邻域里第 i % K 个偏移（K = (2r + 1)^3，x 最快）。
lc::Int3 candidate_block(const lc::BufferInt &blocks, lc::UInt i, lc::Int r) {
    lc::UInt d = lc::cast<uint>(2 * r + 1);
    lc::UInt s = i / (d * d * d), k = i % (d * d * d);
    lc::Int3 base = lc::make_int3(blocks.read(3u * s), blocks.read(3u * s + 1u), blocks.read(3u * s + 2u));
    return base + lc::make_int3(lc::cast<int>(k % d) - r, lc::cast<int>((k / d) % d) - r,
                                lc::cast<int>(k / (d * d)) - r);
}

using luisa::int3;
using luisa::uint3;
using luisa::float3;
}  // namespace

struct BlockVolume::Impl {
    lc::Device &device;
    ParallelPrimitives &prims;
    int32_t lo[3];
    uint32_t dim[3];
    uint32_t pages;
    std::vector<float> backgrounds;

    // 页表形式：扁平（默认）或哈希。哈希页表里 page 是容量 = pages 的开放寻址表，没有 lo / dim 的限制；
    // 主机侧留一份块表（host_blocks），改拓扑后据此重建表（规格第 7 节：第一版哈希表在主机侧重建，GPU 只读）。
    bool hashed = false;
    uint32_t capacity = 0u;
    std::vector<int32_t> host_blocks;

    uint32_t n = 0u;                    // 活跃块数 = 已用槽位数
    IntBuffer blocks;                   // 3 * n：槽位 → 块坐标
    IntBuffer page;                     // pages：页表下标 → 槽位，-1 = 未激活
    std::vector<FloatBuffer> channels;  // n * 512
    UIntBuffer flags, list, count;      // 标记、压缩结果、计数

    // 页表下标 i 的格子：周围 r 块内有活跃块、自己未激活时 mark[i] = 1。
    lc::Shader1D<IntBuffer, UIntBuffer, int, uint32_t, uint32_t, uint32_t> mark_dilate;
    // 第 i 个新块：页表下标 list[i]，槽位 base + i。
    lc::Shader1D<UIntBuffer, IntBuffer, IntBuffer, uint32_t, int, int, int, uint32_t, uint32_t> append_blocks;
    lc::Shader1D<FloatBuffer, uint32_t, float> fill;
    // 逐体素算术（Volume Math）：out[i] = f(in[i])，op 见 BlockVolume::map。
    lc::Shader1D<FloatBuffer, FloatBuffer, uint32_t, float, float> map_step;
    // Clip (Voxels): voxels whose centre is outside [lo, hi) (world voxel units) become 0.
    lc::Shader1D<FloatBuffer, FloatBuffer, IntBuffer, float3, float3> clip_step;
    // Combine：out[i] = f(a[ia[block]], b[ib[block]])；ia / ib = 结果块对应的源块槽位，-1 = 该源没有这个块。
    lc::Shader1D<FloatBuffer, FloatBuffer, FloatBuffer, IntBuffer, IntBuffer, uint32_t, float, float, uint32_t>
        combine_step;
    // 稠密数组 -> 块：槽位 s 偏移 l 的体素取 src[p]（p 在 [0, ext) 内），否则背景值。float4 版取分量 comp。
    lc::Shader1D<IntBuffer, FloatBuffer, FloatBuffer, int3, float> import_dense;
    lc::Shader1D<IntBuffer, lc::Buffer<luisa::float4>, FloatBuffer, int3, float, uint32_t> import_dense4;
    lc::Shader1D<IntBuffer, FloatBuffer, FloatBuffer, int3> export_dense_step;
    lc::Shader1D<IntBuffer, FloatBuffer, lc::Buffer<luisa::float4>, int3, uint32_t> export_dense4_step;
    // 槽位 s 的块里有没有偏离背景的值；first 为 0 时和已有标记取或。
    lc::Shader1D<FloatBuffer, UIntBuffer, float, float, uint32_t> mark_keep;
    // 未保留的槽位从页表里删掉。
    lc::Shader1D<IntBuffer, UIntBuffer, IntBuffer, int, int, int, uint32_t, uint32_t> unpage_dropped;
    // 新槽位 j 取旧槽位 list[j] 的坐标，并写回页表。
    lc::Shader1D<IntBuffer, UIntBuffer, IntBuffer, IntBuffer, int, int, int, uint32_t, uint32_t> repack_blocks;
    lc::Shader1D<FloatBuffer, UIntBuffer, FloatBuffer> repack_channel;
    // 哈希页表专用：候选标记、按坐标取键、相邻去重、追加新块、只重排块坐标（不碰页表）。
    lc::Shader1D<IntBuffer, IntBuffer, UIntBuffer, uint32_t, int, uint32_t, int3, int3> mark_candidates;
    lc::Shader1D<UIntBuffer, IntBuffer, UIntBuffer, int, int, int> gather_key;
    lc::Shader1D<UIntBuffer, IntBuffer, UIntBuffer, int> mark_unique;
    lc::Shader1D<UIntBuffer, UIntBuffer, IntBuffer, uint32_t, int> append_candidates;
    lc::Shader1D<IntBuffer, UIntBuffer, IntBuffer> repack_coords;
    // add_blocks：候选块 i 还没激活时 flag = 1；新块写进扁平页表。
    lc::Shader1D<IntBuffer, UIntBuffer, int> scatter_page;

    // 读取参数
    uint32_t bounded = 0u;
    int32_t blo[3] = {0, 0, 0}, bhi[3] = {0, 0, 0};
    std::vector<uint32_t> borders;
    std::vector<int32_t> axes;          // -1 = 体素中心，0/1/2 = 面
    float h = 1.f;

#define DL_WHERE IntBuffer, int3, uint3, uint32_t, int3, int3, uint32_t, float, IntBuffer, uint32_t
    lc::Shader1D<DL_WHERE, FloatBuffer, float, int, IntBuffer, FloatBuffer> read_points;
    lc::Shader1D<DL_WHERE, FloatBuffer, float, int, FloatBuffer, FloatBuffer> sample_points;
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, IntBuffer, float, float> diffuse_step;
    // 一维可分离滤波：out(p) = sum_k w[k] * in(p + (k - radius) * axis)，k = 0 .. 2 * radius
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, IntBuffer, float, FloatBuffer, int, int> filter_step;
    // 逐体素表达式解释器（Volume Wrangle）：prog 每条指令 5 个整数 (op, dst, a, b, c)，寄存器 64 个，
    // r0..r5 = x y z i j k；init 是寄存器初值（常量）；loads / stores 各 8 个槽位，值是寄存器号（-1 = 没用）。
    lc::Shader1D<IntBuffer, FloatBuffer, IntBuffer, IntBuffer, IntBuffer, uint32_t, float3, float, FloatBuffer,
                 FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer,
                 FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer>
        wrangle_step;
    // 平均曲率流一步：phi += rate * (laplacian - n.H.n / |grad|^2)；活跃块外的邻居读成中心值
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, IntBuffer, float> curvature_flow_step;
    // Renormalize SDF 的三个 kernel：播种（零交叉处的距离，其余 1e30）、Godunov Jacobi 一步、写回（带符号）
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, FloatBuffer, IntBuffer> eik_seed;
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, FloatBuffer, IntBuffer> eik_step;
    lc::Shader1D<FloatBuffer, FloatBuffer, FloatBuffer> eik_finish;
    // Extrapolate 一步：未知体素取已知邻居里 sdf 最小者的值
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, IntBuffer> extrap_step;
    lc::Shader1D<FloatBuffer, FloatBuffer, float> known_init;
    // 连通域标记：label = mask ? 槽位体素序号 + 1 : 1e30；传播一步取 6 邻居最小值，changed 原子计数
    lc::Shader1D<FloatBuffer, FloatBuffer, float> label_init;
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, IntBuffer, UIntBuffer> label_step;
    // 每块一个线程：min / max / sum 写成 3 个 float
    lc::Shader1D<FloatBuffer, FloatBuffer> reduce_step;
    lc::Shader1D<IntBuffer, FloatBuffer, IntBuffer, float, uint32_t> bounds_step;
    lc::Shader1D<IntBuffer, UIntBuffer, FloatBuffer, FloatBuffer, int3, int3, int3, float> reframe_step;
    // 共轭梯度投影用：q = (6 p - sum of neighbours) / h^2（活跃块外读 0 = Dirichlet）；out = a u + b v；每块点积；面速度减压力梯度
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, IntBuffer, uint32_t> laplace_step;
    lc::Shader1D<FloatBuffer, FloatBuffer, FloatBuffer, float, float> lin_step;
    lc::Shader1D<FloatBuffer, FloatBuffer, FloatBuffer> dot_step;
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, FloatBuffer, IntBuffer, int, uint32_t> grad_sub_step;
    // 势流：marker 通道 1 = 固体，0 = 流体，读到活跃块外 = -1（开放边界）
    lc::Shader1D<FloatBuffer, FloatBuffer> solid_mark;
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, IntBuffer, float3> pf_div_step;
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, FloatBuffer, IntBuffer> pf_laplace_step;
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, FloatBuffer, IntBuffer, int, float> pf_vel_step;
    // 三维卷积：out(p) = sum w[(z, y, x)] * in(p + (x - r, y - r, z - r))，权重 x 最快；读到活跃块外给背景
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, IntBuffer, float, FloatBuffer, int> convolve_step;
    // 中值：(2r+1)^3 邻域的中位数，r <= 2
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, IntBuffer, float, int> median_step;
    lc::Shader1D<DL_WHERE, IntBuffer, UIntBuffer> mark_missing;
    lc::Shader1D<DL_WHERE, IntBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, lc::float4, lc::float4,
                 lc::float4, lc::float4, lc::float2>
        gas_burn_step;
    lc::Shader1D<DL_WHERE, IntBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer,
                 FloatBuffer, FloatBuffer, float, uint32_t, uint32_t>
        gas_source_step;
    lc::Shader1D<DL_WHERE, IntBuffer, FloatBuffer, FloatBuffer, FloatBuffer, float, float, float, float, float>
        gas_buoyancy_step;
    lc::Shader1D<DL_WHERE, IntBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer> gas_solid_step;
    lc::Shader1D<DL_WHERE, IntBuffer, FloatBuffer, FloatBuffer, float, int> gas_wall_step;
    lc::Shader1D<DL_WHERE, IntBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer,
                 FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer,
                 float, uint32_t>
        gas_advect_step;
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, FloatBuffer, IntBuffer, float, float>
        advect_step;
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, FloatBuffer, float, float, float, FloatBuffer, IntBuffer>
        divergence_step;
    // 点撒入：每个点（体素单位）按三线性权重原子累加到周围 8 个体素；落在未激活块的部分丢弃
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer> splat_step;
    // 旋度：out = curl 的分量 comp（0 x，1 y，2 z）或长度（3）；面速度先平均到体素中心再做中心差分
    lc::Shader1D<DL_WHERE, FloatBuffer, FloatBuffer, FloatBuffer, float, float, float, FloatBuffer, IntBuffer,
                 uint32_t>
        curl_step;
#undef DL_WHERE

    // 先传读取参数，再传 kernel 自己的参数。
    template<typename Shader, typename... Args>
    auto with_where(Shader &shader, uint32_t channel, Args &&...args) {
        return shader(page, int3{lo[0], lo[1], lo[2]}, uint3{dim[0], dim[1], dim[2]}, bounded,
                      int3{blo[0], blo[1], blo[2]}, int3{bhi[0], bhi[1], bhi[2]}, borders.at(channel), h,
                      blocks, hashed ? capacity - 1u : 0u, std::forward<Args>(args)...);
    }

    void compile_reads() {
#define DL_WHERE_ARGS lc::BufferInt pg, lc::Int3 plo, lc::UInt3 pdim, lc::UInt bnd, lc::Int3 bl, lc::Int3 bh, \
                      lc::UInt brd, lc::Float hh, lc::BufferInt wblk, lc::UInt hmask
#define DL_WHERE_MAKE Where w{pg, plo, pdim, bnd, bl, bh, brd, hh, wblk, hmask}; lc::Int none = -1
        lc::Kernel1D missing_kernel = [](DL_WHERE_ARGS, lc::BufferInt cand, lc::BufferUInt flag) {
            DL_WHERE_MAKE;
            lc::UInt i = lc::dispatch_id().x;
            lc::Int3 b = lc::make_int3(cand.read(3u * i), cand.read(3u * i + 1u), cand.read(3u * i + 2u));
            flag.write(i, lc::select(0u, 1u, find_slot(w, b) < 0));
        };
        mark_missing = device.compile(missing_kernel);

        lc::Kernel1D burn_kernel = [](DL_WHERE_ARGS, lc::BufferInt blk, lc::BufferFloat f, lc::BufferFloat t,
                                      lc::BufferFloat d, lc::BufferFloat g, lc::Float4 time, lc::Float4 outputs,
                                      lc::Float4 smoke, lc::Float4 cop, lc::Float2 range) {
            DL_WHERE_MAKE;
            (void)none;
            lc::UInt v = lc::dispatch_id().x;
            $if (inside(w, voxel_of(blk, v))) {
                lc::Float4 r = gas::burn_cell(lc::make_float4(f.read(v), t.read(v), d.read(v), g.read(v)), time,
                                              outputs, smoke, cop, range);
                f.write(v, r.x); t.write(v, r.y); d.write(v, r.z); g.write(v, r.w);
            };
        };
        gas_burn_step = device.compile(burn_kernel);

        lc::Kernel1D source_kernel = [](DL_WHERE_ARGS, lc::BufferInt blk, lc::BufferFloat f, lc::BufferFloat t,
                                        lc::BufferFloat d, lc::BufferFloat g, lc::BufferFloat sf, lc::BufferFloat st,
                                        lc::BufferFloat sd, lc::BufferFloat sg, lc::Float dt, lc::UInt is_rate, lc::UInt mask) {
            DL_WHERE_MAKE;
            (void)none;
            lc::UInt v = lc::dispatch_id().x;
            $if (inside(w, voxel_of(blk, v))) {
                lc::Float4 r = gas::merge_cell(lc::make_float4(f.read(v), t.read(v), d.read(v), g.read(v)),
                                               lc::make_float4(sf.read(v), st.read(v), sd.read(v), sg.read(v)), dt,
                                               is_rate != 0u);
                $if ((mask & 1u) != 0u) { f.write(v, r.x); };
                $if ((mask & 2u) != 0u) { t.write(v, r.y); };
                $if ((mask & 4u) != 0u) { d.write(v, r.z); };
                $if ((mask & 8u) != 0u) { g.write(v, r.w); };
            };
        };
        gas_source_step = device.compile(source_kernel);

        lc::Kernel1D buoyancy_kernel = [](DL_WHERE_ARGS, lc::BufferInt blk, lc::BufferFloat vel, lc::BufferFloat t,
                                          lc::BufferFloat d, lc::Float bgt, lc::Float bgd, lc::Float dt,
                                          lc::Float buoy, lc::Float weight) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Int3 below = p - lc::make_int3(0, 1, 0);
            // a y face is valid for y in [lo, hi] (one more than the cells), x and z inside the box
            lc::Bool valid = w.bounded == 0u | (p.x >= w.blo.x & p.x < w.bhi.x & p.y >= w.blo.y & p.y <= w.bhi.y &
                                                p.z >= w.blo.z & p.z < w.bhi.z);
            $if (valid) {
                lc::Float tt = 0.5f * (read_value(t, w, bgt, none, home_slot, home_block, below) +
                                       read_value(t, w, bgt, none, home_slot, home_block, p));
                lc::Float dd = 0.5f * (read_value(d, w, bgd, none, home_slot, home_block, below) +
                                       read_value(d, w, bgd, none, home_slot, home_block, p));
                vel.write(v, vel.read(v) + gas::buoyancy_delta(tt, dd, lc::make_float3(dt, buoy, weight)));
            };
        };
        gas_buoyancy_step = device.compile(buoyancy_kernel);

        lc::Kernel1D gas_solid_kernel = [](DL_WHERE_ARGS, lc::BufferInt blk, lc::BufferFloat f, lc::BufferFloat t,
                                           lc::BufferFloat d, lc::BufferFloat g, lc::BufferFloat sdf) {
            DL_WHERE_MAKE;
            (void)none;
            lc::UInt v = lc::dispatch_id().x;
            $if (inside(w, voxel_of(blk, v)) & (sdf.read(v) < 0.0f)) {
                f.write(v, 0.0f); t.write(v, 0.0f); d.write(v, 0.0f); g.write(v, 0.0f);
            };
        };
        gas_solid_step = device.compile(gas_solid_kernel);

        lc::Kernel1D wall_kernel = [](DL_WHERE_ARGS, lc::BufferInt blk, lc::BufferFloat face, lc::BufferFloat sdf,
                                      lc::Float bgs, lc::Int axis) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Int3 e = lc::make_int3(lc::cast<int>(axis == 0), lc::cast<int>(axis == 1), lc::cast<int>(axis == 2));
            // a face of this axis is valid for index in [lo, hi] along the axis, inside the box on the others
            lc::Int3 ext = lc::make_int3(w.bhi) - w.blo;
            lc::Int3 rel = p - w.blo;
            lc::Int3 lim = ext - 1 + e;
            lc::Bool valid = w.bounded == 0u | (lc::all(rel >= 0) & lc::all(rel <= lim));
            $if (valid) {
                $if ((read_value(sdf, w, bgs, none, home_slot, home_block, p - e) < 0.0f) |
                     (read_value(sdf, w, bgs, none, home_slot, home_block, p) < 0.0f)) {
                    face.write(v, 0.0f);
                };
            };
        };
        gas_wall_step = device.compile(wall_kernel);

        lc::Kernel1D gas_advect_kernel = [](DL_WHERE_ARGS, lc::BufferInt blk, lc::BufferFloat f, lc::BufferFloat t,
                                            lc::BufferFloat d, lc::BufferFloat g, lc::BufferFloat u, lc::BufferFloat vv,
                                            lc::BufferFloat ww, lc::BufferFloat of, lc::BufferFloat ot,
                                            lc::BufferFloat od, lc::BufferFloat og, lc::BufferFloat ou,
                                            lc::BufferFloat ov, lc::BufferFloat ow, lc::Float dth, lc::UInt midpoint) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int none_slot = -1; lc::Int3 none_block = lc::make_int3(0, 0, 0);
            lc::Float zero = 0.f;
            lc::Int ax = 0, ay = 1, az = 2;
            auto vel_at = [&](lc::Float3 q) {
                return lc::make_float3(sample_value(u, w, zero, ax, none_slot, none_block, q),
                                       sample_value(vv, w, zero, ay, none_slot, none_block, q),
                                       sample_value(ww, w, zero, az, none_slot, none_block, q));
            };
            auto backtrace = [&](lc::Float3 q) {
                lc::Float3 vel = vel_at(q);
                $if (midpoint != 0u) { vel = vel_at(q - (0.5f * dth) * vel); };
                return q - dth * vel;
            };
            lc::Float nf = f.read(v), nt = t.read(v), nd = d.read(v);
            lc::Float nu = u.read(v), nv = vv.read(v), nw = ww.read(v);
            lc::Int3 ext = w.bhi - w.blo;
            lc::Int3 rel = p - w.blo;
            // One loop body for the cell (task 0) and the three faces (tasks 1..3): a single copy of the
            // backtrace keeps the kernel small enough for the CUDA compiler.
            $for (task, 0u, 4u) {
                lc::Float3 off = lc::make_float3(0.5f, 0.5f, 0.5f) -
                                 0.5f * lc::make_float3(lc::cast<float>(task == 1u), lc::cast<float>(task == 2u),
                                                        lc::cast<float>(task == 3u));
                lc::Int3 e = lc::make_int3(lc::cast<int>(task == 1u), lc::cast<int>(task == 2u),
                                           lc::cast<int>(task == 3u));
                lc::Bool ok = lc::select(w.bounded == 0u | (lc::all(rel >= 0) & lc::all(rel <= ext - 1 + e)),
                                         inside(w, p), task == 0u);
                $if (ok) {
                    lc::Float3 old = backtrace(lc::make_float3(p) + off);
                    $if (task == 0u) {
                        nf = sample_value(f, w, zero, none, none_slot, none_block, old);
                        nt = sample_value(t, w, zero, none, none_slot, none_block, old);
                        nd = sample_value(d, w, zero, none, none_slot, none_block, old);
                        $if (lc::any(old < lc::make_float3(w.blo)) | lc::any(old > lc::make_float3(w.bhi))) {
                            nf = 0.f; nt = 0.f; nd = 0.f;
                        };
                    } $elif (task == 1u) {
                        nu = sample_value(u, w, zero, ax, none_slot, none_block, old);
                    } $elif (task == 2u) {
                        nv = sample_value(vv, w, zero, ay, none_slot, none_block, old);
                    } $else {
                        nw = sample_value(ww, w, zero, az, none_slot, none_block, old);
                    };
                };
            };
            of.write(v, nf); ot.write(v, nt); od.write(v, nd); og.write(v, g.read(v));
            ou.write(v, nu); ov.write(v, nv); ow.write(v, nw);
        };
        gas_advect_step = device.compile(gas_advect_kernel);

        lc::Kernel1D read_kernel = [](DL_WHERE_ARGS, lc::BufferFloat ch, lc::Float bg, lc::Int axis, lc::BufferInt pts,
                                      lc::BufferFloat out) {
            DL_WHERE_MAKE;
            lc::UInt i = lc::dispatch_id().x;
            lc::Int3 p = lc::make_int3(pts.read(3u * i), pts.read(3u * i + 1u), pts.read(3u * i + 2u));
            lc::Int none_slot = -1; lc::Int3 none_block = lc::make_int3(0, 0, 0);
            out.write(i, read_value(ch, w, bg, axis, none_slot, none_block, p));
        };
        read_points = device.compile(read_kernel);

        lc::Kernel1D sample_kernel = [](DL_WHERE_ARGS, lc::BufferFloat ch, lc::Float bg, lc::Int axis, lc::BufferFloat pts,
                                        lc::BufferFloat out) {
            DL_WHERE_MAKE;
            lc::UInt i = lc::dispatch_id().x;
            lc::Float3 q = lc::make_float3(pts.read(3u * i), pts.read(3u * i + 1u), pts.read(3u * i + 2u));
            lc::Int none_slot = -1; lc::Int3 none_block = lc::make_int3(0, 0, 0);
            out.write(i, sample_value(ch, w, bg, axis, none_slot, none_block, q));
        };
        sample_points = device.compile(sample_kernel);

        lc::Kernel1D diffuse_kernel = [](DL_WHERE_ARGS, lc::BufferFloat old, lc::BufferFloat out,
                                         lc::BufferInt blk, lc::Float bg, lc::Float rate) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Float c = old.read(v);
            $if (inside(w, p)) {
                lc::Float sum = read_value(old, w, bg, none, home_slot, home_block, p - lc::make_int3(1, 0, 0)) +
                                read_value(old, w, bg, none, home_slot, home_block, p + lc::make_int3(1, 0, 0)) +
                                read_value(old, w, bg, none, home_slot, home_block, p - lc::make_int3(0, 1, 0)) +
                                read_value(old, w, bg, none, home_slot, home_block, p + lc::make_int3(0, 1, 0)) +
                                read_value(old, w, bg, none, home_slot, home_block, p - lc::make_int3(0, 0, 1)) +
                                read_value(old, w, bg, none, home_slot, home_block, p + lc::make_int3(0, 0, 1));
                c = c + (sum / 6.f - c) * rate;
            };
            out.write(v, c);
        };
        diffuse_step = device.compile(diffuse_kernel);
        lc::Kernel1D filter_kernel = [](DL_WHERE_ARGS, lc::BufferFloat old, lc::BufferFloat out, lc::BufferInt blk,
                                        lc::Float bg, lc::BufferFloat weights, lc::Int radius, lc::Int axis) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Int3 dir = lc::make_int3(lc::select(0, 1, axis == 0), lc::select(0, 1, axis == 1),
                                         lc::select(0, 1, axis == 2));
            lc::Float sum = 0.f;
            $for (k, 0, 2 * radius + 1) {
                sum += weights.read(lc::cast<uint>(k)) *
                       read_value(old, w, bg, none, home_slot, home_block, p + dir * (k - radius));
            };
            out.write(v, sum);
        };
        filter_step = device.compile(filter_kernel);
        lc::Kernel1D convolve_kernel = [](DL_WHERE_ARGS, lc::BufferFloat old, lc::BufferFloat out, lc::BufferInt blk,
                                          lc::Float bg, lc::BufferFloat weights, lc::Int radius) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Int size = 2 * radius + 1;
            lc::Float sum = 0.f;
            $for (z, 0, size) {
                $for (y, 0, size) {
                    $for (x, 0, size) {
                        lc::Float wt = weights.read(lc::cast<uint>(x + size * (y + size * z)));
                        $if (wt != 0.f) {
                            sum += wt * read_value(old, w, bg, none, home_slot, home_block,
                                                   p + lc::make_int3(x - radius, y - radius, z - radius));
                        };
                    };
                };
            };
            out.write(v, sum);
        };
        convolve_step = device.compile(convolve_kernel);
        lc::Kernel1D solid_kernel = [](lc::BufferFloat sdf, lc::BufferFloat mark) {
            auto i = lc::dispatch_id().x;
            mark.write(i, lc::ite(sdf.read(i) < 0.f, 1.f, 0.f));
        };
        solid_mark = device.compile(solid_kernel);
        lc::Kernel1D pf_div_kernel = [](DL_WHERE_ARGS, lc::BufferFloat mark, lc::BufferFloat out, lc::BufferInt blk,
                                        lc::Float3 bgv) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Float div = 0.f;
            for (int axis = 0; axis < 3; ++axis) {
                lc::Int3 e = lc::make_int3(axis == 0 ? 1 : 0, axis == 1 ? 1 : 0, axis == 2 ? 1 : 0);
                lc::Float up = read_value(mark, w, -1.f, none, home_slot, home_block, p + e);
                lc::Float lo = read_value(mark, w, -1.f, none, home_slot, home_block, p - e);
                lc::Float comp = axis == 0 ? bgv.x : (axis == 1 ? bgv.y : bgv.z);
                div += (lc::ite(up > 0.5f, 0.f, comp) - lc::ite(lo > 0.5f, 0.f, comp)) / w.h;
            }
            out.write(v, lc::ite(mark.read(v) < 0.5f, div, 0.f));
        };
        pf_div_step = device.compile(pf_div_kernel);
        lc::Kernel1D pf_laplace_kernel = [](DL_WHERE_ARGS, lc::BufferFloat mark, lc::BufferFloat x, lc::BufferFloat out,
                                            lc::BufferInt blk) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Float c = x.read(v);
            lc::Float q = 0.f;
            for (int axis = 0; axis < 3; ++axis)
                for (int side = -1; side <= 1; side += 2) {
                    lc::Int3 e = lc::make_int3(axis == 0 ? side : 0, axis == 1 ? side : 0, axis == 2 ? side : 0);
                    lc::Float m = read_value(mark, w, -1.f, none, home_slot, home_block, p + e);
                    lc::Float nb = read_value(x, w, 0.f, none, home_slot, home_block, p + e);
                    // solid: nothing; open (outside): p - 0; fluid: p - nb
                    q += lc::ite(m > 0.5f, 0.f, c - lc::ite(m < -0.5f, 0.f, nb));
                }
            out.write(v, lc::ite(mark.read(v) < 0.5f, q / (w.h * w.h), 0.f));
        };
        pf_laplace_step = device.compile(pf_laplace_kernel);
        lc::Kernel1D pf_vel_kernel = [](DL_WHERE_ARGS, lc::BufferFloat mark, lc::BufferFloat x, lc::BufferFloat out,
                                        lc::BufferInt blk, lc::Int axis, lc::Float bgv) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Int3 e = lc::make_int3(lc::select(0, 1, axis == 0), lc::select(0, 1, axis == 1), lc::select(0, 1, axis == 2));
            lc::Float lo_mark = read_value(mark, w, -1.f, none, home_slot, home_block, p - e);
            lc::Float lo_x = read_value(x, w, 0.f, none, home_slot, home_block, p - e);
            lc::Float lo_p = lc::ite(lo_mark < -0.5f, 0.f, lo_x);                   // outside: p = 0
            lc::Bool open_face = (mark.read(v) < 0.5f) & (lo_mark < 0.5f);
            out.write(v, lc::ite(open_face, bgv - (x.read(v) - lo_p) / w.h, 0.f));
        };
        pf_vel_step = device.compile(pf_vel_kernel);
        // mirror != 0（Gas Solver 的开放盒，稠密求解器的奇镜像）：包围盒外的邻居读成 -x(自己)，即压力在盒面上为 0；
        // 盒内但未激活的块仍读 0。包围盒外的体素不属于未知数，输出 0。
        lc::Kernel1D laplace_kernel = [](DL_WHERE_ARGS, lc::BufferFloat x, lc::BufferFloat out, lc::BufferInt blk,
                                         lc::UInt mirror) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Float me = x.read(v);
            lc::Float sum = 0.f;
            for (int axis = 0; axis < 3; ++axis) {
                lc::Int3 e = lc::make_int3(axis == 0 ? 1 : 0, axis == 1 ? 1 : 0, axis == 2 ? 1 : 0);
                lc::Float up = read_value(x, w, 0.f, none, home_slot, home_block, p + e);
                lc::Float dn = read_value(x, w, 0.f, none, home_slot, home_block, p - e);
                $if ((mirror != 0u) & !inside(w, p + e)) { up = -me; };
                $if ((mirror != 0u) & !inside(w, p - e)) { dn = -me; };
                sum += up + dn;
            }
            lc::Float r = (6.f * me - sum) / (w.h * w.h);
            $if ((mirror != 0u) & !inside(w, p)) { r = 0.f; };
            out.write(v, r);
        };
        laplace_step = device.compile(laplace_kernel);
        lc::Kernel1D lin_kernel = [](lc::BufferFloat u, lc::BufferFloat v, lc::BufferFloat out, lc::Float a, lc::Float b) {
            auto i = lc::dispatch_id().x;
            out.write(i, a * u.read(i) + b * v.read(i));
        };
        lin_step = device.compile(lin_kernel);
        lc::Kernel1D dot_kernel = [](lc::BufferFloat u, lc::BufferFloat v, lc::BufferFloat out) {
            auto b = lc::dispatch_id().x;
            lc::Float sum = 0.f;
            $for (k, 0u, 512u) { sum += u.read(b * 512u + k) * v.read(b * 512u + k); };
            out.write(b, sum);
        };
        dot_step = device.compile(dot_kernel);
        lc::Kernel1D grad_sub_kernel = [](DL_WHERE_ARGS, lc::BufferFloat face, lc::BufferFloat x, lc::BufferFloat out,
                                          lc::BufferInt blk, lc::Int axis, lc::UInt mirror) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Int3 e = lc::make_int3(lc::select(0, 1, axis == 0), lc::select(0, 1, axis == 1), lc::select(0, 1, axis == 2));
            lc::Float lower = read_value(x, w, 0.f, none, home_slot, home_block, p - e);
            lc::Float here = x.read(v);
            // odd mirror at the box walls: the ghost cell next to a wall face holds minus the cell inside
            $if ((mirror != 0u) & !inside(w, p - e)) { lower = -here; };
            $if ((mirror != 0u) & !inside(w, p)) { here = -lower; };
            out.write(v, face.read(v) - (here - lower) / w.h);
        };
        grad_sub_step = device.compile(grad_sub_kernel);
        lc::Kernel1D reduce_kernel = [](lc::BufferFloat in, lc::BufferFloat out) {
            auto b = lc::dispatch_id().x;
            lc::Float lo = in.read(b * 512u), hi = lo, sum = 0.f;
            $for (k, 0u, 512u) {
                lc::Float v = in.read(b * 512u + k);
                lo = lc::min(lo, v);
                hi = lc::max(hi, v);
                sum += v;
            };
            out.write(3u * b, lo);
            out.write(3u * b + 1u, hi);
            out.write(3u * b + 2u, sum);
        };
        reduce_step = device.compile(reduce_kernel);
        lc::Kernel1D bounds_kernel = [](lc::BufferInt blk, lc::BufferFloat in, lc::BufferInt out,
                                       lc::Float tolerance, lc::UInt first) {
            auto b = lc::dispatch_id().x;
            lc::Int3 lo = lc::make_int3(2147483647), hi = lc::make_int3(-2147483647);
            $if (first == 0u) {
                lo = lc::make_int3(out.read(b*6u), out.read(b*6u+1u), out.read(b*6u+2u));
                hi = lc::make_int3(out.read(b*6u+3u), out.read(b*6u+4u), out.read(b*6u+5u));
            };
            $for (k, 0u, 512u) {
                lc::UInt v = b * 512u + k;
                $if (lc::abs(in.read(v)) > tolerance) {
                    lc::Int3 p = voxel_of(blk, v);
                    lo = lc::min(lo, p);
                    hi = lc::max(hi, p + 1);
                };
            };
            out.write(b*6u, lo.x); out.write(b*6u+1u, lo.y); out.write(b*6u+2u, lo.z);
            out.write(b*6u+3u, hi.x); out.write(b*6u+4u, hi.y); out.write(b*6u+5u, hi.z);
        };
        bounds_step = device.compile(bounds_kernel);
        lc::Kernel1D reframe_kernel = [](lc::BufferInt blk, lc::BufferUInt slots, lc::BufferFloat src,
                                        lc::BufferFloat dst, lc::Int3 shift, lc::Int3 old_ext,
                                        lc::Int3 new_ext, lc::Float bg) {
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Float value = bg;
            $if (lc::all(p < new_ext) & lc::all(p - shift < old_ext)) {
                value = src.read(slots.read(v / bv) * bv + v % bv);
            };
            dst.write(v, value);
        };
        reframe_step = device.compile(reframe_kernel);
        lc::Kernel1D label_init_kernel = [](lc::BufferFloat in, lc::BufferFloat label, lc::Float level) {
            auto i = lc::dispatch_id().x;
            label.write(i, lc::ite(in.read(i) >= level, lc::cast<float>(i) + 1.f, 1e30f));
        };
        label_init = device.compile(label_init_kernel);
        lc::Kernel1D label_kernel = [](DL_WHERE_ARGS, lc::BufferFloat label, lc::BufferFloat out, lc::BufferInt blk,
                                       lc::BufferUInt changed) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Float cur = label.read(v);
            lc::Float best = cur;
            $if (cur < 1e29f) {
                for (int axis = 0; axis < 3; ++axis) {
                    lc::Int3 e = lc::make_int3(axis == 0 ? 1 : 0, axis == 1 ? 1 : 0, axis == 2 ? 1 : 0);
                    best = lc::min(best, read_value(label, w, 1e30f, none, home_slot, home_block, p + e));
                    best = lc::min(best, read_value(label, w, 1e30f, none, home_slot, home_block, p - e));
                }
            };
            $if (best < cur) { changed.atomic(0u).fetch_add(1u); };
            out.write(v, best);
        };
        label_step = device.compile(label_kernel);
        lc::Kernel1D seed_kernel = [](DL_WHERE_ARGS, lc::BufferFloat phi, lc::BufferFloat dist, lc::BufferFloat fixed,
                                      lc::BufferInt blk) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Float c = phi.read(v);
            lc::Bool cross = false;
            lc::Float grad2 = 0.f;
            for (int axis = 0; axis < 3; ++axis) {
                lc::Int3 e = lc::make_int3(axis == 0 ? 1 : 0, axis == 1 ? 1 : 0, axis == 2 ? 1 : 0);
                lc::Float hi = read_value(phi, w, 1e30f, none, home_slot, home_block, p + e);
                lc::Float lo = read_value(phi, w, 1e30f, none, home_slot, home_block, p - e);
                cross = cross | ((lc::abs(hi) < 1e29f) & ((hi < 0.f) != (c < 0.f))) |
                        ((lc::abs(lo) < 1e29f) & ((lo < 0.f) != (c < 0.f)));
                lc::Float hv = lc::ite(lc::abs(hi) < 1e29f, hi, 0.f), lv = lc::ite(lc::abs(lo) < 1e29f, lo, 0.f);
                grad2 += ((lv - hv) / (2.f * w.h)) * ((lv - hv) / (2.f * w.h));
            }
            lc::Float grad = lc::sqrt(lc::max(grad2, 1e-12f));
            lc::Float seed = lc::min(lc::abs(c) / lc::max(grad, 1e-6f), lc::abs(c));
            dist.write(v, lc::ite(cross, seed, 1e30f));
            fixed.write(v, lc::ite(cross, 1.f, 0.f));
        };
        eik_seed = device.compile(seed_kernel);
        lc::Kernel1D eik_kernel = [](DL_WHERE_ARGS, lc::BufferFloat dist, lc::BufferFloat fixed, lc::BufferFloat out,
                                     lc::BufferInt blk) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Float cur = dist.read(v);
            lc::Float m[3];
            for (int axis = 0; axis < 3; ++axis) {
                lc::Int3 e = lc::make_int3(axis == 0 ? 1 : 0, axis == 1 ? 1 : 0, axis == 2 ? 1 : 0);
                m[axis] = lc::min(read_value(dist, w, 1e30f, none, home_slot, home_block, p + e),
                                  read_value(dist, w, 1e30f, none, home_slot, home_block, p - e));
            }
            lc::Float a = lc::min(m[0], lc::min(m[1], m[2]));
            lc::Float c = lc::max(m[0], lc::max(m[1], m[2]));
            lc::Float b = lc::max(lc::min(m[0], m[1]), lc::min(lc::max(m[0], m[1]), m[2]));
            lc::Float hh1 = w.h;
            lc::Float d1 = a + hh1;
            lc::Float d2 = lc::ite(b < 1e29f, (a + b + lc::sqrt(lc::max(2.f * hh1 * hh1 - (a - b) * (a - b), 0.f))) * 0.5f,
                                   1e30f);
            lc::Float s3 = a + b + c;
            lc::Float disc = s3 * s3 - 3.f * (a * a + b * b + c * c - hh1 * hh1);
            lc::Float d3 = lc::ite(c < 1e29f, (s3 + lc::sqrt(lc::max(disc, 0.f))) / 3.f, 1e30f);
            lc::Float nw = lc::ite(d1 <= b, d1, lc::ite(d2 <= c, d2, d3));
            lc::Bool take = (nw < 1e29f) & (fixed.read(v) < 0.5f);
            out.write(v, lc::ite(take, lc::min(cur, nw), cur));
        };
        eik_step = device.compile(eik_kernel);
        lc::Kernel1D finish_kernel = [](lc::BufferFloat phi, lc::BufferFloat dist, lc::BufferFloat out) {
            auto i = lc::dispatch_id().x;
            lc::Float d = dist.read(i);
            lc::Float c = phi.read(i);
            out.write(i, lc::ite(d < 1e29f, lc::ite(c < 0.f, -d, d), c));
        };
        eik_finish = device.compile(finish_kernel);
        lc::Kernel1D extrap_kernel = [](DL_WHERE_ARGS, lc::BufferFloat f, lc::BufferFloat phi, lc::BufferFloat known,
                                        lc::BufferFloat f_out, lc::BufferFloat known_out, lc::BufferInt blk) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Float k0 = known.read(v);
            lc::Float best_phi = 1e30f;
            lc::Float best_val = f.read(v);
            // array order z, y, x; low side first (matches the numpy reference)
            for (int axis = 2; axis >= 0; --axis)
                for (int side = -1; side <= 1; side += 2) {
                    lc::Int3 e = lc::make_int3(axis == 0 ? side : 0, axis == 1 ? side : 0, axis == 2 ? side : 0);
                    lc::Int3 q = p + e;
                    lc::Float nk = read_value(known, w, 0.f, none, home_slot, home_block, q);
                    lc::Float np = read_value(phi, w, 0.f, none, home_slot, home_block, q);
                    lc::Float nv = read_value(f, w, 0.f, none, home_slot, home_block, q);
                    lc::Bool better = (nk > 0.5f) & (np < best_phi);
                    best_phi = lc::ite(better, np, best_phi);
                    best_val = lc::ite(better, nv, best_val);
                }
            lc::Bool fill = (k0 < 0.5f) & (best_phi < 1e29f);
            f_out.write(v, lc::ite(fill, best_val, f.read(v)));
            known_out.write(v, lc::ite(fill | (k0 > 0.5f), 1.f, 0.f));
        };
        extrap_step = device.compile(extrap_kernel);
        lc::Kernel1D known_kernel = [](lc::BufferFloat phi, lc::BufferFloat known, lc::Float level) {
            auto i = lc::dispatch_id().x;
            known.write(i, lc::ite(phi.read(i) <= level, 1.f, 0.f));
        };
        known_init = device.compile(known_kernel);
        lc::Kernel1D flow_kernel = [](DL_WHERE_ARGS, lc::BufferFloat old, lc::BufferFloat out, lc::BufferInt blk,
                                      lc::Float rate) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Float c = old.read(v);
            auto at = [&](int dx, int dy, int dz) -> lc::Float {      // a far sentinel marks "not an active voxel"
                lc::Float value = read_value(old, w, 1e30f, none, home_slot, home_block, p + lc::make_int3(dx, dy, dz));
                return lc::ite(lc::abs(value) > 1e29f, c, value);
            };
            lc::Float hh2 = w.h * w.h;
            lc::Float gx = (at(1, 0, 0) - at(-1, 0, 0)) / (2.f * w.h);
            lc::Float gy = (at(0, 1, 0) - at(0, -1, 0)) / (2.f * w.h);
            lc::Float gz = (at(0, 0, 1) - at(0, 0, -1)) / (2.f * w.h);
            lc::Float hxx = (at(1, 0, 0) - 2.f * c + at(-1, 0, 0)) / hh2;
            lc::Float hyy = (at(0, 1, 0) - 2.f * c + at(0, -1, 0)) / hh2;
            lc::Float hzz = (at(0, 0, 1) - 2.f * c + at(0, 0, -1)) / hh2;
            lc::Float hxy = (at(1, 1, 0) - at(1, -1, 0) - at(-1, 1, 0) + at(-1, -1, 0)) / (4.f * hh2);
            lc::Float hxz = (at(1, 0, 1) - at(1, 0, -1) - at(-1, 0, 1) + at(-1, 0, -1)) / (4.f * hh2);
            lc::Float hyz = (at(0, 1, 1) - at(0, 1, -1) - at(0, -1, 1) + at(0, -1, -1)) / (4.f * hh2);
            lc::Float norm2 = gx * gx + gy * gy + gz * gz;
            lc::Float nhn = gx * gx * hxx + gy * gy * hyy + gz * gz * hzz +
                            2.f * (gx * gy * hxy + gx * gz * hxz + gy * gz * hyz);
            lc::Float term = (hxx + hyy + hzz) - nhn / lc::max(norm2, 1e-12f);
            out.write(v, lc::ite(norm2 > 1e-12f, c + rate * term, c));
        };
        curvature_flow_step = device.compile(flow_kernel);
        lc::Kernel1D wrangle_kernel = [](lc::BufferInt blk, lc::BufferFloat init, lc::BufferInt prog,
                                         lc::BufferInt loads, lc::BufferInt stores, lc::UInt nops, lc::Float3 origin,
                                         lc::Float h, lc::BufferFloat i0, lc::BufferFloat i1, lc::BufferFloat i2,
                                         lc::BufferFloat i3, lc::BufferFloat i4, lc::BufferFloat i5, lc::BufferFloat i6,
                                         lc::BufferFloat i7, lc::BufferFloat o0, lc::BufferFloat o1, lc::BufferFloat o2,
                                         lc::BufferFloat o3, lc::BufferFloat o4, lc::BufferFloat o5, lc::BufferFloat o6,
                                         lc::BufferFloat o7) {
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::ArrayFloat<64> r;
            $for (k, 0u, 64u) { r[k] = init.read(k); };
            lc::Float3 c = (lc::make_float3(p) + 0.5f) * h + origin;
            r[0] = c.x; r[1] = c.y; r[2] = c.z;
            r[3] = lc::cast<float>(p.x); r[4] = lc::cast<float>(p.y); r[5] = lc::cast<float>(p.z);
            const lc::BufferFloat *ins[8] = {&i0, &i1, &i2, &i3, &i4, &i5, &i6, &i7};
            const lc::BufferFloat *outs[8] = {&o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7};
            for (int k = 0; k < 8; ++k) {
                lc::Int reg = loads.read(uint(k));
                $if (reg >= 0) { r[reg] = ins[k]->read(v); };
            }
            $for (pc, 0u, nops) {
                lc::UInt base = pc * 5u;
                lc::Int op = prog.read(base);
                lc::Int dst = prog.read(base + 1u);
                lc::Float a = r[prog.read(base + 2u)];
                lc::Float b = r[prog.read(base + 3u)];
                lc::Float cc = r[prog.read(base + 4u)];
                lc::Float res = a;                                                                          // 0 mov
                auto pick = [&](int code, lc::Float value) { res = lc::ite(op == code, value, res); };
                pick(1, a + b); pick(2, a - b); pick(3, a * b); pick(4, a / b);
                pick(5, lc::pow(a, b)); pick(6, a - b * lc::floor(a / b)); pick(7, -a);
                pick(8, lc::sin(a)); pick(9, lc::cos(a)); pick(10, lc::tan(a));
                pick(11, lc::sqrt(lc::max(a, 0.f))); pick(12, lc::exp(a)); pick(13, lc::log(lc::max(a, 1e-30f)));
                pick(14, lc::abs(a)); pick(15, lc::min(a, b)); pick(16, lc::max(a, b));
                pick(17, lc::clamp(a, b, cc)); pick(18, lc::ite(a != 0.f, b, cc));
                pick(19, lc::floor(a)); pick(20, lc::ceil(a)); pick(21, lc::sign(a));
                lc::Float t = lc::clamp((cc - a) / (b - a), 0.f, 1.f);
                pick(22, t * t * (3.f - 2.f * t));                                                          // smoothstep(a, b, c)
                pick(23, a * (1.f - cc) + b * cc);                                                          // mix(a, b, c)
                pick(24, lc::ite(a < b, 1.f, 0.f)); pick(25, lc::ite(a <= b, 1.f, 0.f));
                pick(26, lc::ite(a > b, 1.f, 0.f)); pick(27, lc::ite(a >= b, 1.f, 0.f));
                pick(28, lc::ite(a == b, 1.f, 0.f)); pick(29, lc::ite(a != b, 1.f, 0.f));
                pick(30, lc::ite((a != 0.f) & (b != 0.f), 1.f, 0.f)); pick(31, lc::ite((a != 0.f) | (b != 0.f), 1.f, 0.f));
                r[dst] = res;
            };
            for (int k = 0; k < 8; ++k) {
                lc::Int reg = stores.read(uint(k));
                $if (reg >= 0) { outs[k]->write(v, r[reg]); };
            }
        };
        wrangle_step = device.compile(wrangle_kernel);
        lc::Kernel1D median_kernel = [](DL_WHERE_ARGS, lc::BufferFloat old, lc::BufferFloat out, lc::BufferInt blk,
                                        lc::Float bg, lc::Int radius) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::ArrayFloat<125> a;
            lc::Int count = 0;
            $for (z, -radius, radius + 1) {
                $for (y, -radius, radius + 1) {
                    $for (x, -radius, radius + 1) {
                        lc::Float value = read_value(old, w, bg, none, home_slot, home_block, p + lc::make_int3(x, y, z));
                        lc::Int j = count;                                      // insertion sort, ascending
                        $while (j > 0 & a[j - 1] > value) {
                            a[j] = a[j - 1];
                            j -= 1;
                        };
                        a[j] = value;
                        count += 1;
                    };
                };
            };
            out.write(v, a[count / 2]);
        };
        median_step = device.compile(median_kernel);

        lc::Kernel1D advect_kernel = [](DL_WHERE_ARGS, lc::BufferFloat old, lc::BufferFloat out,
                                        lc::BufferFloat vx, lc::BufferFloat vy, lc::BufferFloat vz,
                                        lc::BufferInt blk, lc::Float bg, lc::Float dt) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            lc::Float c = old.read(v);
            $if (inside(w, p)) {
                lc::Float3 vel = lc::make_float3(vx.read(v), vy.read(v), vz.read(v));
                c = sample_value(old, w, bg, none, home_slot, home_block,
                                 lc::make_float3(p) + 0.5f - vel * (dt / hh));
            };
            out.write(v, c);
        };
        advect_step = device.compile(advect_kernel);

        // 面属性的散度写到 out（中心通道）。三个面通道共用 w 里的边界设置。
        lc::Kernel1D divergence_kernel = [](DL_WHERE_ARGS, lc::BufferFloat fx, lc::BufferFloat fy,
                                            lc::BufferFloat fz, lc::Float bx, lc::Float by, lc::Float bz,
                                            lc::BufferFloat out, lc::BufferInt blk) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            $if (inside(w, p)) {
                lc::Int ax = 0, ay = 1, az = 2;
                lc::Float d = read_value(fx, w, bx, ax, home_slot, home_block, p + lc::make_int3(1, 0, 0)) -
                              read_value(fx, w, bx, ax, home_slot, home_block, p) +
                              read_value(fy, w, by, ay, home_slot, home_block, p + lc::make_int3(0, 1, 0)) -
                              read_value(fy, w, by, ay, home_slot, home_block, p) +
                              read_value(fz, w, bz, az, home_slot, home_block, p + lc::make_int3(0, 0, 1)) -
                              read_value(fz, w, bz, az, home_slot, home_block, p);
                out.write(v, d / hh);
            };
        };
        divergence_step = device.compile(divergence_kernel);
        lc::Kernel1D splat_kernel = [](DL_WHERE_ARGS, lc::BufferFloat ch, lc::BufferFloat points) {
            DL_WHERE_MAKE;
            lc::UInt i = lc::dispatch_id().x;
            lc::Float3 g = lc::make_float3(points.read(3u * i), points.read(3u * i + 1u), points.read(3u * i + 2u)) - 0.5f;
            lc::Float3 fl = lc::floor(g);
            lc::Float3 fr = g - fl;
            lc::Int3 base = lc::make_int3(fl);
            for (int dz = 0; dz < 2; ++dz)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        lc::Float wx = dx ? fr.x : 1.f - fr.x;
                        lc::Float wy = dy ? fr.y : 1.f - fr.y;
                        lc::Float wz = dz ? fr.z : 1.f - fr.z;
                        lc::Int3 q = base + lc::make_int3(dx, dy, dz);
                        lc::Int s = find_slot(w, q >> 3);
                        $if (s >= 0) {
                            lc::Int3 local = q & 7;
                            ch.atomic(lc::cast<uint>(s) * bv + lc::cast<uint>(local.x + 8 * (local.y + 8 * local.z)))
                                .fetch_add(wx * wy * wz);
                        };
                    }
        };
        splat_step = device.compile(splat_kernel);
        lc::Kernel1D curl_kernel = [](DL_WHERE_ARGS, lc::BufferFloat fx, lc::BufferFloat fy, lc::BufferFloat fz,
                                      lc::Float bx, lc::Float by, lc::Float bz, lc::BufferFloat out,
                                      lc::BufferInt blk, lc::UInt comp) {
            DL_WHERE_MAKE;
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Int home_slot = lc::cast<int>(v / bv);
            lc::Int3 home_block = p >> 3;
            $if (inside(w, p)) {
                lc::Int ax = 0, ay = 1, az = 2;
                auto centre = [&](int a, lc::Int3 q) -> lc::Float {          // velocity component a at the voxel centre
                    lc::Int3 e = lc::make_int3(a == 0 ? 1 : 0, a == 1 ? 1 : 0, a == 2 ? 1 : 0);
                    const lc::BufferFloat &f = a == 0 ? fx : (a == 1 ? fy : fz);
                    lc::Float bg = a == 0 ? bx : (a == 1 ? by : bz);
                    lc::Int axis = a == 0 ? ax : (a == 1 ? ay : az);
                    return 0.5f * (read_value(f, w, bg, axis, home_slot, home_block, q) +
                                   read_value(f, w, bg, axis, home_slot, home_block, q + e));
                };
                auto diff = [&](int a, int d) -> lc::Float {                 // d u_a / d x_d
                    lc::Int3 e = lc::make_int3(d == 0 ? 1 : 0, d == 1 ? 1 : 0, d == 2 ? 1 : 0);
                    return (centre(a, p + e) - centre(a, p - e)) / (2.f * hh);
                };
                lc::Float cx = diff(2, 1) - diff(1, 2);
                lc::Float cy = diff(0, 2) - diff(2, 0);
                lc::Float cz = diff(1, 0) - diff(0, 1);
                lc::Float r = lc::ite(comp == 0u, cx, lc::ite(comp == 1u, cy, cz));
                r = lc::ite(comp == 3u, lc::sqrt(cx * cx + cy * cy + cz * cz), r);
                out.write(v, r);
            };
        };
        curl_step = device.compile(curl_kernel);
#undef DL_WHERE_ARGS
#undef DL_WHERE_MAKE
    }

    // 缓冲池（2026-12-09，docs/volume.md 9.1 第 1 项）：改拓扑和逐体素 kernel 每次都新建、释放整块通道缓冲，
    // 在"每个 substep 一次"的频率下，显存分配和同步比 kernel 本身还贵。take 取一块不小于 floats 的缓冲
    // （内容不确定），put 把通道里旧的那块放回池里。池里的缓冲都已确认没有在途 kernel（调用方先 synchronize）。
    std::vector<FloatBuffer> pool;
    FloatBuffer take(uint32_t floats) {
        size_t best = pool.size();
        for (size_t i = 0; i < pool.size(); ++i)
            if (pool[i].size() >= floats && (best == pool.size() || pool[i].size() < pool[best].size())) best = i;
        if (best == pool.size()) return device.create_buffer<float>(floats + floats / 4u + bv);
        FloatBuffer b = std::move(pool[best]);
        pool.erase(pool.begin() + best);
        return b;
    }
    void put(FloatBuffer &slot, FloatBuffer &&fresh) {
        pool.push_back(std::move(slot));
        slot = std::move(fresh);
        while (pool.size() > 4u) {   // 丢最小的
            size_t smallest = 0;
            for (size_t i = 1; i < pool.size(); ++i)
                if (pool[i].size() < pool[smallest].size()) smallest = i;
            pool.erase(pool.begin() + smallest);
        }
    }
    // 哈希 Dilate 的候选缓冲：只增不减。
    UIntBuffer sc_flags, sc_list, sc_keys, sc_first, sc_uniq;
    void reserve(UIntBuffer &b, uint32_t n_elems) {
        if (b.size() < n_elems) b = device.create_buffer<uint32_t>(n_elems + n_elems / 4u + 64u);
    }

    Impl(lc::Device &d, ParallelPrimitives &p, const int32_t l[3], const uint32_t m[3], std::vector<float> bg,
         bool use_hash)
        : device{d}, prims{p}, lo{l[0], l[1], l[2]}, dim{m[0], m[1], m[2]}, backgrounds{std::move(bg)},
          hashed{use_hash} {
        if (hashed) {   // 哈希页表不限范围：lo / dim 不用，表容量随块数变
            lo[0] = lo[1] = lo[2] = 0;
            dim[0] = dim[1] = dim[2] = 1u;
            pages = capacity = 64u;
            page = device.create_buffer<int32_t>(capacity);
            std::vector<int32_t> empty(capacity, -1);
            lc::Stream init = device.create_stream(lc::StreamTag::COMPUTE);
            init << page.view().copy_from(empty.data()) << lc::synchronize();
        } else {
            const uint64_t total = uint64_t(dim[0]) * dim[1] * dim[2];
            if (total == 0u || total > max_dispatch) throw std::invalid_argument("page table must have 1..2^30 blocks");
            pages = uint32_t(total);
            page = device.create_buffer<int32_t>(pages);
        }
        flags = device.create_buffer<uint32_t>(pages);
        list = device.create_buffer<uint32_t>(pages);
        count = device.create_buffer<uint32_t>(1u);

        lc::Kernel1D mark_kernel = [](lc::BufferInt pg, lc::BufferUInt mark, lc::Int r, lc::UInt dx, lc::UInt dy,
                                      lc::UInt dz) {
            lc::UInt i = lc::dispatch_id().x;
            lc::Int x = lc::cast<int>(i % dx);
            lc::Int y = lc::cast<int>((i / dx) % dy);
            lc::Int z = lc::cast<int>(i / (dx * dy));
            lc::Int nx = lc::cast<int>(dx), ny = lc::cast<int>(dy), nz = lc::cast<int>(dz);
            lc::UInt m = 0u;
            $if (pg.read(i) < 0) {
                lc::Int z0 = lc::max(z - r, 0), z1 = lc::min(z + r + 1, nz);
                lc::Int y0 = lc::max(y - r, 0), y1 = lc::min(y + r + 1, ny);
                lc::Int x0 = lc::max(x - r, 0), x1 = lc::min(x + r + 1, nx);
                $for (zz, z0, z1) {
                    $for (yy, y0, y1) {
                        $for (xx, x0, x1) {
                            $if (pg.read(xx + nx * (yy + ny * zz)) >= 0) { m = 1u; };
                        };
                    };
                };
            };
            mark.write(i, m);
        };
        mark_dilate = device.compile(mark_kernel);

        lc::Kernel1D append_kernel = [](lc::BufferUInt idx, lc::BufferInt blk, lc::BufferInt pg, lc::UInt base,
                                        lc::Int lx, lc::Int ly, lc::Int lz, lc::UInt dx, lc::UInt dy) {
            lc::UInt i = lc::dispatch_id().x;
            lc::UInt p = idx.read(i);
            lc::UInt s = base + i;
            blk.write(3u * s + 0u, lx + lc::cast<int>(p % dx));
            blk.write(3u * s + 1u, ly + lc::cast<int>((p / dx) % dy));
            blk.write(3u * s + 2u, lz + lc::cast<int>(p / (dx * dy)));
            pg.write(p, lc::cast<int>(s));
        };
        append_blocks = device.compile(append_kernel);

        lc::Kernel1D fill_kernel = [](lc::BufferFloat buf, lc::UInt offset, lc::Float value) {
            buf.write(offset + lc::dispatch_id().x, value);
        };
        fill = device.compile(fill_kernel);
        lc::Kernel1D map_kernel = [](lc::BufferFloat in, lc::BufferFloat out, lc::UInt op, lc::Float a, lc::Float b) {
            auto i = lc::dispatch_id().x;
            lc::Float v = in.read(i);
            lc::Float r = v * a + b;                                                    // 0 Multiply Add
            r = lc::ite(op == 1u, lc::clamp(v, lc::min(a, b), lc::max(a, b)), r);       // 1 Clamp
            r = lc::ite(op == 2u, lc::abs(v), r);                                       // 2 Absolute
            r = lc::ite(op == 3u, 1.0f - v, r);                                         // 3 Invert
            r = lc::ite(op == 4u, lc::ite(v >= a, 1.0f, 0.0f), r);                      // 4 Threshold
            r = lc::ite(op == 5u, lc::pow(lc::abs(v), a) * lc::sign(v), r);             // 5 Power
            lc::Float t = lc::clamp((v - a) / (b - a), 0.f, 1.f);
            r = lc::ite(op == 6u, t, r);                                                // 6 Remap (a..b -> 0..1)
            r = lc::ite(op == 7u, t * t * (3.f - 2.f * t), r);                          // 7 Smoothstep(a, b)
            out.write(i, r);
        };
        map_step = device.compile(map_kernel);
        lc::Kernel1D clip_kernel = [](lc::BufferFloat in, lc::BufferFloat out, lc::BufferInt blk, lc::Float3 lo,
                                      lc::Float3 hi) {
            auto i = lc::dispatch_id().x;
            lc::UInt s = i / 512u;
            lc::UInt v = i % 512u;
            lc::Int3 p = lc::make_int3(blk.read(3u * s), blk.read(3u * s + 1u), blk.read(3u * s + 2u)) * 8 +
                         lc::make_int3(lc::cast<int>(v % 8u), lc::cast<int>((v / 8u) % 8u), lc::cast<int>(v / 64u));
            lc::Float3 c = lc::make_float3(p) + 0.5f;
            lc::Bool inside = lc::all(c >= lo) & lc::all(c < hi);
            out.write(i, lc::ite(inside, in.read(i), 0.0f));
        };
        clip_step = device.compile(clip_kernel);
        lc::Kernel1D combine_kernel = [](lc::BufferFloat fa, lc::BufferFloat fb, lc::BufferFloat out, lc::BufferInt ia,
                                         lc::BufferInt ib, lc::UInt op, lc::Float blend, lc::Float missing,
                                         lc::UInt union_region) {
            auto i = lc::dispatch_id().x;
            lc::UInt blk = i / 512u;
            lc::UInt v = i % 512u;
            lc::Int sa = ia.read(blk);
            lc::Int sb = ib.read(blk);
            lc::Float x = missing;
            lc::Float y = missing;
            lc::UInt ua = lc::cast<uint>(lc::max(sa, 0)) * 512u + v;
            lc::UInt ub = lc::cast<uint>(lc::max(sb, 0)) * 512u + v;
            $if(sa >= 0) { x = fa.read(ua); };
            $if(sb >= 0) { y = fb.read(ub); };
            lc::Float r = x + y;                                                          // 0 Add
            r = lc::ite(op == 1u, x - y, r);                                              // 1 Subtract
            r = lc::ite(op == 2u, x * y, r);                                              // 2 Multiply
            r = lc::ite(op == 3u, lc::max(x, y), r);                                      // 3 Maximum
            r = lc::ite(op == 4u, lc::min(x, y), r);                                      // 4 Minimum
            r = lc::ite(op == 5u, y, r);                                                  // 5 Replace
            r = lc::ite(op == 6u, x, r);                                                  // 6 Keep A
            r = lc::ite(op == 7u, lc::min(x, y), r);                                      // 7 SDF Union
            r = lc::ite(op == 8u, lc::max(x, y), r);                                      // 8 SDF Intersection
            r = lc::ite(op == 9u, lc::max(x, -y), r);                                     // 9 SDF Difference
            r = lc::ite(op == 10u, x * (1.0f - blend) + y * blend, r);                    // 10 Morph
            // B has no such block: outside the Union region the result is A as it is
            r = lc::ite((sb < 0) & (union_region == 0u), x, r);
            out.write(i, r);
        };
        combine_step = device.compile(combine_kernel);

        lc::Kernel1D import_kernel = [](lc::BufferInt blk, lc::BufferFloat src, lc::BufferFloat out, lc::Int3 ext,
                                        lc::Float bg) {
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Float r = bg;
            $if (lc::all(p >= 0) & lc::all(p < ext)) {
                r = src.read(lc::cast<uint>(p.x + ext.x * (p.y + ext.y * p.z)));
            };
            out.write(v, r);
        };
        import_dense = device.compile(import_kernel);
        lc::Kernel1D import4_kernel = [](lc::BufferInt blk, lc::BufferFloat4 src, lc::BufferFloat out, lc::Int3 ext,
                                         lc::Float bg, lc::UInt comp) {
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            lc::Float r = bg;
            $if (lc::all(p >= 0) & lc::all(p < ext)) {
                lc::Float4 q = src.read(lc::cast<uint>(p.x + ext.x * (p.y + ext.y * p.z)));
                r = lc::select(lc::select(lc::select(q.x, q.y, comp == 1u), q.z, comp == 2u), q.w, comp == 3u);
            };
            out.write(v, r);
        };
        import_dense4 = device.compile(import4_kernel);

        lc::Kernel1D export_kernel = [](lc::BufferInt blk, lc::BufferFloat chan, lc::BufferFloat dst, lc::Int3 ext) {
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            $if (lc::all(p >= 0) & lc::all(p < ext)) {
                dst.write(lc::cast<uint>(p.x + ext.x * (p.y + ext.y * p.z)), chan.read(v));
            };
        };
        export_dense_step = device.compile(export_kernel);
        lc::Kernel1D export4_kernel = [](lc::BufferInt blk, lc::BufferFloat chan, lc::BufferFloat4 dst, lc::Int3 ext,
                                         lc::UInt comp) {
            lc::UInt v = lc::dispatch_id().x;
            lc::Int3 p = voxel_of(blk, v);
            $if (lc::all(p >= 0) & lc::all(p < ext)) {
                lc::UInt i = lc::cast<uint>(p.x + ext.x * (p.y + ext.y * p.z));
                lc::Float4 q = dst.read(i);
                lc::Float x = chan.read(v);
                dst.write(i, lc::make_float4(lc::select(q.x, x, comp == 0u), lc::select(q.y, x, comp == 1u),
                                             lc::select(q.z, x, comp == 2u), lc::select(q.w, x, comp == 3u)));
            };
        };
        export_dense4_step = device.compile(export4_kernel);

        lc::Kernel1D keep_kernel = [](lc::BufferFloat chan, lc::BufferUInt keep, lc::Float bg, lc::Float tol,
                                      lc::UInt first) {
            lc::UInt s = lc::dispatch_id().x;
            lc::UInt k = 0u;
            $if (first == 0u) { k = keep.read(s); };
            $for (v, bv) {
                $if (lc::abs(chan.read(s * bv + v) - bg) > tol) { k = 1u; };
            };
            keep.write(s, k);
        };
        mark_keep = device.compile(keep_kernel);

        lc::Kernel1D unpage_kernel = [](lc::BufferInt blk, lc::BufferUInt keep, lc::BufferInt pg, lc::Int lx,
                                        lc::Int ly, lc::Int lz, lc::UInt dx, lc::UInt dy) {
            lc::UInt s = lc::dispatch_id().x;
            $if (keep.read(s) == 0u) {
                lc::UInt x = lc::cast<uint>(blk.read(3u * s + 0u) - lx);
                lc::UInt y = lc::cast<uint>(blk.read(3u * s + 1u) - ly);
                lc::UInt z = lc::cast<uint>(blk.read(3u * s + 2u) - lz);
                pg.write(x + dx * (y + dy * z), -1);
            };
        };
        unpage_dropped = device.compile(unpage_kernel);

        lc::Kernel1D repack_kernel = [](lc::BufferInt old_blk, lc::BufferUInt kept, lc::BufferInt new_blk,
                                        lc::BufferInt pg, lc::Int lx, lc::Int ly, lc::Int lz, lc::UInt dx,
                                        lc::UInt dy) {
            lc::UInt j = lc::dispatch_id().x;
            lc::UInt s = kept.read(j);
            lc::Int bx = old_blk.read(3u * s + 0u), by = old_blk.read(3u * s + 1u), bz = old_blk.read(3u * s + 2u);
            new_blk.write(3u * j + 0u, bx);
            new_blk.write(3u * j + 1u, by);
            new_blk.write(3u * j + 2u, bz);
            lc::UInt x = lc::cast<uint>(bx - lx), y = lc::cast<uint>(by - ly), z = lc::cast<uint>(bz - lz);
            pg.write(x + dx * (y + dy * z), lc::cast<int>(j));
        };
        repack_blocks = device.compile(repack_kernel);

        lc::Kernel1D repack_channel_kernel = [](lc::BufferFloat old_c, lc::BufferUInt kept, lc::BufferFloat new_c) {
            lc::UInt v = lc::dispatch_id().x;
            new_c.write(v, old_c.read(kept.read(v / bv) * bv + v % bv));
        };
        repack_channel = device.compile(repack_channel_kernel);

        lc::Kernel1D mark_cand_kernel = [](lc::BufferInt pg, lc::BufferInt blk, lc::BufferUInt mark, lc::UInt mask,
                                           lc::Int r, lc::UInt bounded, lc::Int3 blo, lc::Int3 bhi) {
            lc::UInt i = lc::dispatch_id().x;
            lc::Int3 cb = candidate_block(blk, i, r);
            lc::Int found = find_hashed(pg, blk, mask, cb);
            // with a bounding box only blocks that can hold its voxels (or the high-side face layer) are candidates
            lc::Bool outside = (bounded != 0u) & (lc::any(cb < blo) | lc::any(cb > bhi));
            mark.write(i, lc::select(0u, 1u, (found < 0) & !outside));
        };
        mark_candidates = device.compile(mark_cand_kernel);

        // 候选排序用三趟稳定基数排序：先 x，再 y，最后 z，所以结果按 (z, y, x) 升序，和扁平页表的下标顺序一样。
        lc::Kernel1D key_kernel = [](lc::BufferUInt perm, lc::BufferInt blk, lc::BufferUInt keys, lc::Int axis,
                                     lc::Int min_v, lc::Int r) {
            lc::UInt j = lc::dispatch_id().x;
            lc::UInt idx = perm.read(j);
            lc::Int3 b = candidate_block(blk, idx, r);
            lc::Int c = lc::select(lc::select(b.z, b.y, axis == 1), b.x, axis == 0);
            keys.write(j, lc::cast<uint>(c) - lc::cast<uint>(min_v));
        };
        gather_key = device.compile(key_kernel);

        lc::Kernel1D unique_kernel = [](lc::BufferUInt perm, lc::BufferInt blk, lc::BufferUInt mark, lc::Int r) {
            lc::UInt j = lc::dispatch_id().x;
            lc::UInt m = 1u;
            $if (j > 0u) {
                lc::UInt ia = perm.read(j), ib = perm.read(j - 1u);
                lc::Int3 a = candidate_block(blk, ia, r);
                lc::Int3 b = candidate_block(blk, ib, r);
                $if (lc::all(a == b)) { m = 0u; };
            };
            mark.write(j, m);
        };
        mark_unique = device.compile(unique_kernel);

        lc::Kernel1D append_cand_kernel = [](lc::BufferUInt perm, lc::BufferUInt uniq, lc::BufferInt blk, lc::UInt base,
                                             lc::Int r) {
            lc::UInt t = lc::dispatch_id().x;
            lc::UInt pos = uniq.read(t);
            lc::UInt idx = perm.read(pos);
            lc::Int3 b = candidate_block(blk, idx, r);
            lc::UInt s = base + t;
            blk.write(3u * s + 0u, b.x);
            blk.write(3u * s + 1u, b.y);
            blk.write(3u * s + 2u, b.z);
        };
        append_candidates = device.compile(append_cand_kernel);

        lc::Kernel1D repack_coords_kernel = [](lc::BufferInt old_blk, lc::BufferUInt kept, lc::BufferInt new_blk) {
            lc::UInt j = lc::dispatch_id().x;
            lc::UInt s = kept.read(j);
            new_blk.write(3u * j + 0u, old_blk.read(3u * s + 0u));
            new_blk.write(3u * j + 1u, old_blk.read(3u * s + 1u));
            new_blk.write(3u * j + 2u, old_blk.read(3u * s + 2u));
        };
        repack_coords = device.compile(repack_coords_kernel);

        lc::Kernel1D scatter_page_kernel = [](lc::BufferInt pg, lc::BufferUInt idx, lc::Int base) {
            lc::UInt j = lc::dispatch_id().x;
            pg.write(idx.read(j), base + lc::cast<int>(j));
        };
        scatter_page = device.compile(scatter_page_kernel);

        borders.assign(backgrounds.size(), 0u);
        axes.assign(backgrounds.size(), -1);
        compile_reads();
    }

    uint32_t read_count(lc::Stream &stream) {
        uint32_t c = 0u;
        stream << count.view(0, 1).copy_to(&c) << lc::synchronize();
        return c;
    }

    // 槽位数至少 m：缓冲够大就什么都不做；不够的才换成带 25% 余量的新缓冲，前 n 个槽位拷过去。
    void grow(lc::Stream &stream, uint32_t m) {
        if (uint64_t(m) * bv > max_dispatch) throw std::length_error("too many blocks (at most 2^21)");
        const uint32_t want = std::max(m, 1u);
        if (blocks.size() < 3u * want) {
            const uint32_t cap = want + want / 4u + 16u;
            auto nb = device.create_buffer<int32_t>(3u * cap);
            if (n > 0u) stream << nb.view(0, 3u * n).copy_from(blocks.view(0, 3u * n));
            stream << lc::synchronize();
            blocks = std::move(nb);
        }
        for (auto &c : channels) {
            if (c.size() >= size_t(bv) * want) continue;
            auto nc = take(bv * want);
            if (n > 0u) stream << nc.view(0, bv * n).copy_from(c.view(0, bv * n));
            stream << lc::synchronize();
            put(c, std::move(nc));
        }
    }

    // 哈希页表：按主机侧的块表（槽位 = 下标）重建表并上传。块重复时抛 std::invalid_argument。
    void set_hash_table(lc::Stream &stream, std::vector<int32_t> coords) {
        const uint32_t cap = hash_capacity(uint32_t(coords.size() / 3u));
        auto table = build_hash_table(coords, cap);
        if (cap != capacity) page = device.create_buffer<int32_t>(cap);
        capacity = pages = cap;
        stream << page.view().copy_from(table.data()) << lc::synchronize();
        host_blocks = std::move(coords);
    }
    // 改拓扑之后：把块表读回主机，重建哈希表。
    void rebuild_hash(lc::Stream &stream) {
        std::vector<int32_t> coords(3u * n);
        if (n > 0u) stream << blocks.view(0, 3u * n).copy_to(coords.data()) << lc::synchronize();
        set_hash_table(stream, std::move(coords));
    }

    // 哈希页表的 Dilate（NanoVDB 的 TopologyBuilder 流程，候选 → 排序 → 去重 → 追加）：
    // 每个活跃块向立方邻域发出 K = (2r + 1)^3 个候选，不在表里的留下，按 (z, y, x) 排序去重，追加成新块。
    // 候选范围由主机侧块表的包围盒给出，只用来决定排序键的位数。
    uint32_t dilate_hash(lc::Stream &stream, int r) {
        const uint64_t d = 2u * uint32_t(r) + 1u, k = d * d * d;
        if (uint64_t(n) * k > max_dispatch) throw std::length_error("dilate would make too many candidates");
        const uint32_t total = uint32_t(uint64_t(n) * k);
        int64_t mn[3] = {INT64_MAX, INT64_MAX, INT64_MAX}, mx[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
        for (uint32_t s = 0; s < n; ++s)
            for (int a = 0; a < 3; ++a) {
                mn[a] = std::min<int64_t>(mn[a], host_blocks[3u * s + a]);
                mx[a] = std::max<int64_t>(mx[a], host_blocks[3u * s + a]);
            }
        reserve(sc_flags, total);
        reserve(sc_list, total);
        auto &cand_flags = sc_flags;
        auto &cand_list = sc_list;
        stream << mark_candidates(page, blocks, cand_flags, capacity - 1u, r, bounded,
                                  int3{blo[0] >> 3, blo[1] >> 3, blo[2] >> 3}, int3{bhi[0] >> 3, bhi[1] >> 3, bhi[2] >> 3})
                      .dispatch(total);
        prims.compact(stream, cand_flags.view(), cand_list.view(), count.view(), total);
        const uint32_t m = read_count(stream);
        if (m == 0u) return 0u;
        reserve(sc_keys, m);
        auto &keys = sc_keys;
        for (int axis = 0; axis < 3; ++axis) {   // 最低位的轴先排
            const int64_t min_v = mn[axis] - r, span = (mx[axis] + r) - min_v;
            uint32_t bits = 1u;
            while (bits < 32u && (uint64_t(span) >> bits) != 0u) ++bits;
            stream << gather_key(cand_list, blocks, keys, axis, int32_t(min_v), r).dispatch(m);
            prims.sort_pairs(stream, keys.view(), cand_list.view(0, m), m, bits);
        }
        reserve(sc_first, m);
        reserve(sc_uniq, m);
        auto &first = sc_first;
        auto &uniq = sc_uniq;
        stream << mark_unique(cand_list, blocks, first, r).dispatch(m);
        prims.compact(stream, first.view(), uniq.view(), count.view(), m);
        const uint32_t added = read_count(stream);
        const uint32_t base = n;
        grow(stream, base + added);
        stream << append_candidates(cand_list, uniq, blocks, base, r).dispatch(added);
        for (size_t c = 0; c < channels.size(); ++c)
            stream << fill(channels[c], base * bv, backgrounds[c]).dispatch(added * bv);
        stream << lc::synchronize();
        n = base + added;
        rebuild_hash(stream);
        return added;
    }
};

BlockVolume::BlockVolume(lc::Device &device, ParallelPrimitives &primitives, const int32_t page_lo[3],
                         const uint32_t page_dim[3], std::vector<float> backgrounds, bool hashed)
    : impl_{std::make_unique<Impl>(device, primitives, page_lo, page_dim, std::move(backgrounds), hashed)} {
    auto &s = *impl_;
    s.blocks = device.create_buffer<int32_t>(3u);
    for (size_t c = 0; c < s.backgrounds.size(); ++c) s.channels.push_back(device.create_buffer<float>(bv));
}

BlockVolume::~BlockVolume() = default;

uint32_t BlockVolume::add_channel(lc::Stream &stream, float background) {
    auto &s = *impl_;
    auto buffer = s.device.create_buffer<float>(std::max(s.n, 1u) * bv);
    if (s.n > 0u) stream << s.fill(buffer, 0u, background).dispatch(s.n * bv) << lc::synchronize();
    s.channels.push_back(std::move(buffer));
    s.backgrounds.push_back(background);
    s.borders.push_back(0u);
    s.axes.push_back(-1);
    return uint32_t(s.channels.size() - 1u);
}

void BlockVolume::remove_channel(uint32_t channel) {
    auto &s = *impl_;
    s.channels.at(channel);
    s.channels.erase(s.channels.begin() + channel);
    s.backgrounds.erase(s.backgrounds.begin() + channel);
    s.borders.erase(s.borders.begin() + channel);
    s.axes.erase(s.axes.begin() + channel);
}

uint32_t BlockVolume::block_count() const { return impl_->n; }
uint32_t BlockVolume::channel_count() const { return uint32_t(impl_->channels.size()); }
uint32_t BlockVolume::page_count() const { return impl_->pages; }
bool BlockVolume::hashed() const { return impl_->hashed; }

void BlockVolume::upload(lc::Stream &stream, const std::vector<int32_t> &coords,
                         const std::vector<std::vector<float>> &channels) {
    if (channels.size() != impl_->channels.size()) throw std::invalid_argument("channel count differs from backgrounds");
    for (auto &c : channels)
        if (c.size() != size_t(coords.size() / 3u) * bv) throw std::invalid_argument("each channel needs blocks * 512 values");
    install(stream, coords, &channels);
}

void BlockVolume::activate(lc::Stream &stream, const std::vector<int32_t> &coords) { install(stream, coords, nullptr); }

void BlockVolume::install(lc::Stream &stream, const std::vector<int32_t> &coords,
                          const std::vector<std::vector<float>> *channels) {
    auto &s = *impl_;
    if (coords.size() % 3u != 0u) throw std::invalid_argument("coords must hold x, y, z triples");
    const uint32_t m = uint32_t(coords.size() / 3u);
    // 页表在主机上建：检查范围和重复。
    std::vector<int32_t> pg(s.hashed ? 0u : s.pages, -1);
    for (uint32_t i = 0; i < m && !s.hashed; ++i) {
        int64_t q[3];
        for (int a = 0; a < 3; ++a) {
            q[a] = int64_t(coords[3u * i + a]) - s.lo[a];
            if (q[a] < 0 || q[a] >= int64_t(s.dim[a])) throw std::out_of_range("block outside the page table");
        }
        auto &e = pg[size_t(q[0] + s.dim[0] * (q[1] + s.dim[1] * q[2]))];
        if (e >= 0) throw std::invalid_argument("duplicate block");
        e = int32_t(i);
    }
    if (s.hashed) s.set_hash_table(stream, coords);   // 重复块在这里抛出，之前没有改动任何状态
    s.n = 0u;
    s.grow(stream, m);
    s.n = m;
    if (m > 0u) {
        stream << s.blocks.view(0, 3u * m).copy_from(coords.data());
        for (size_t c = 0; c < s.channels.size(); ++c) {
            if (channels) stream << s.channels[c].view(0, bv * m).copy_from((*channels)[c].data());
            else stream << s.fill(s.channels[c], 0u, s.backgrounds[c]).dispatch(m * bv);
        }
    }
    if (!s.hashed) stream << s.page.view().copy_from(pg.data());
    stream << lc::synchronize();
}

void BlockVolume::import_dense(lc::Stream &stream, uint32_t channel, const lc::Buffer<float> &src,
                               const int32_t extent[3]) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (s.n == 0u) return;
    stream << s.import_dense(s.blocks, src, s.channels[channel], int3{extent[0], extent[1], extent[2]},
                             s.backgrounds[channel])
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

void BlockVolume::import_dense4(lc::Stream &stream, uint32_t channel, const lc::Buffer<luisa::float4> &src,
                                uint32_t component, const int32_t extent[3]) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (component > 3u) throw std::invalid_argument("component must be 0..3");
    if (s.n == 0u) return;
    stream << s.import_dense4(s.blocks, src, s.channels[channel], int3{extent[0], extent[1], extent[2]},
                              s.backgrounds[channel], component)
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

void BlockVolume::export_dense(lc::Stream &stream, uint32_t channel, lc::Buffer<float> &dst,
                               const int32_t extent[3]) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (s.n == 0u) return;
    stream << s.export_dense_step(s.blocks, s.channels[channel], dst, int3{extent[0], extent[1], extent[2]})
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

void BlockVolume::export_dense4(lc::Stream &stream, uint32_t channel, lc::Buffer<luisa::float4> &dst,
                                uint32_t component, const int32_t extent[3]) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (component > 3u) throw std::invalid_argument("component must be 0..3");
    if (s.n == 0u) return;
    stream << s.export_dense4_step(s.blocks, s.channels[channel], dst, int3{extent[0], extent[1], extent[2]},
                                   component)
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

uint32_t BlockVolume::add_blocks(lc::Stream &stream, const std::vector<int32_t> &coords) {
    auto &s = *impl_;
    if (coords.size() % 3u != 0u) throw std::invalid_argument("coords must hold x, y, z triples");
    // 主机侧去重（候选只有发射源那一小撮）；扁平页表同时检查范围，并记下页表下标。
    std::vector<std::array<int32_t, 3>> cand;
    for (size_t i = 0; i < coords.size(); i += 3u) cand.push_back({coords[i], coords[i + 1], coords[i + 2]});
    std::sort(cand.begin(), cand.end(), [](auto &a, auto &b) {
        return std::tie(a[2], a[1], a[0]) < std::tie(b[2], b[1], b[0]);
    });
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    if (cand.empty()) return 0u;
    if (!s.hashed)
        for (auto &c : cand)
            for (int a = 0; a < 3; ++a)
                if (int64_t(c[a]) - s.lo[a] < 0 || int64_t(c[a]) - s.lo[a] >= int64_t(s.dim[a]))
                    throw std::out_of_range("block outside the page table");
    const uint32_t m = uint32_t(cand.size());
    std::vector<uint32_t> missing(m, 1u);
    if (s.n > 0u && !s.channels.empty()) {
        std::vector<int32_t> flat;
        for (auto &c : cand) flat.insert(flat.end(), c.begin(), c.end());
        auto dc = s.device.create_buffer<int32_t>(3u * m);
        auto df = s.device.create_buffer<uint32_t>(m);
        stream << dc.copy_from(flat.data()) << s.with_where(s.mark_missing, 0u, dc, df).dispatch(m)
               << df.copy_to(missing.data()) << lc::synchronize();
    }
    std::vector<int32_t> fresh;
    std::vector<uint32_t> idx;
    for (uint32_t i = 0; i < m; ++i) {
        if (!missing[i]) continue;
        fresh.insert(fresh.end(), cand[i].begin(), cand[i].end());
        if (!s.hashed) {
            uint64_t q[3];
            for (int a = 0; a < 3; ++a) q[a] = uint64_t(int64_t(cand[i][a]) - s.lo[a]);
            idx.push_back(uint32_t(q[0] + s.dim[0] * (q[1] + s.dim[1] * q[2])));
        }
    }
    const uint32_t added = uint32_t(fresh.size() / 3u);
    if (added == 0u) return 0u;
    const uint32_t base = s.n;
    s.grow(stream, base + added);
    stream << s.blocks.view(3u * base, 3u * added).copy_from(fresh.data());
    for (size_t c = 0; c < s.channels.size(); ++c)
        stream << s.fill(s.channels[c], base * bv, s.backgrounds[c]).dispatch(added * bv);
    if (!s.hashed) {
        auto di = s.device.create_buffer<uint32_t>(added);
        stream << di.copy_from(idx.data()) << s.scatter_page(s.page, di, int(base)).dispatch(added);
    }
    stream << lc::synchronize();
    s.n = base + added;
    if (s.hashed) s.rebuild_hash(stream);
    return added;
}

uint32_t BlockVolume::dilate(lc::Stream &stream, uint32_t voxels) {
    auto &s = *impl_;
    if (voxels == 0u || s.n == 0u) return 0u;
    const int r = int((voxels + block_size - 1u) / block_size);
    if (s.hashed) return s.dilate_hash(stream, r);
    stream << s.mark_dilate(s.page, s.flags, r, s.dim[0], s.dim[1], s.dim[2]).dispatch(s.pages);
    s.prims.compact(stream, s.flags.view(), s.list.view(), s.count.view(), s.pages);
    const uint32_t added = s.read_count(stream);
    if (added == 0u) return 0u;
    const uint32_t base = s.n;
    s.grow(stream, base + added);
    stream << s.append_blocks(s.list, s.blocks, s.page, base, s.lo[0], s.lo[1], s.lo[2], s.dim[0], s.dim[1])
                  .dispatch(added);
    for (size_t c = 0; c < s.channels.size(); ++c)
        stream << s.fill(s.channels[c], base * bv, s.backgrounds[c]).dispatch(added * bv);
    stream << lc::synchronize();
    s.n = base + added;
    return added;
}

uint32_t BlockVolume::prune(lc::Stream &stream, float tolerance) {
    auto &s = *impl_;
    if (s.n == 0u) return 0u;
    if (s.hashed && s.flags.size() < s.n) {   // 哈希页表没有按页表大小预留的工作缓冲
        s.flags = s.device.create_buffer<uint32_t>(s.n + s.n / 4u + 64u);
        s.list = s.device.create_buffer<uint32_t>(s.n + s.n / 4u + 64u);
    }
    for (size_t c = 0; c < s.channels.size(); ++c)
        stream << s.mark_keep(s.channels[c], s.flags, s.backgrounds[c], tolerance, c == 0u ? 1u : 0u).dispatch(s.n);
    if (s.channels.empty()) {   // 没有值可比：全部视为背景
        std::vector<uint32_t> zeros(s.n, 0u);
        stream << s.flags.view(0, s.n).copy_from(zeros.data()) << lc::synchronize();
    }
    s.prims.compact(stream, s.flags.view(), s.list.view(), s.count.view(), s.n);
    const uint32_t kept = s.read_count(stream);
    const uint32_t removed = s.n - kept;
    if (removed == 0u) return 0u;
    if (!s.hashed)
        stream << s.unpage_dropped(s.blocks, s.flags, s.page, s.lo[0], s.lo[1], s.lo[2], s.dim[0], s.dim[1])
                      .dispatch(s.n);
    auto nb = s.device.create_buffer<int32_t>(3u * std::max(kept, 1u));
    if (kept > 0u) {
        if (s.hashed) stream << s.repack_coords(s.blocks, s.list, nb).dispatch(kept);
        else
            stream << s.repack_blocks(s.blocks, s.list, nb, s.page, s.lo[0], s.lo[1], s.lo[2], s.dim[0], s.dim[1])
                          .dispatch(kept);
    }
    for (auto &c : s.channels) {
        auto nc = s.take(bv * std::max(kept, 1u));
        if (kept > 0u) stream << s.repack_channel(c, s.list, nc).dispatch(kept * bv);
        stream << lc::synchronize();
        s.put(c, std::move(nc));
    }
    stream << lc::synchronize();
    s.blocks = std::move(nb);
    s.n = kept;
    if (s.hashed) s.rebuild_hash(stream);
    return removed;
}

void BlockVolume::set_bounds(const int32_t lo[3], const int32_t hi[3]) {
    auto &s = *impl_;
    for (int a = 0; a < 3; ++a)
        if (hi[a] <= lo[a]) throw std::invalid_argument("empty bounds");
    s.bounded = 1u;
    std::copy(lo, lo + 3, s.blo);
    std::copy(hi, hi + 3, s.bhi);
}

void BlockVolume::clear_bounds() { impl_->bounded = 0u; }

void BlockVolume::set_border(uint32_t channel, Border border) {
    impl_->borders.at(channel) = static_cast<uint32_t>(border);
}

void BlockVolume::set_face_axis(uint32_t channel, int32_t axis) {
    if (axis < -1 || axis > 2) throw std::invalid_argument("axis must be -1 (center) or 0, 1, 2 (faces)");
    impl_->axes.at(channel) = axis;
}

void BlockVolume::splat(lc::Stream &stream, uint32_t channel, const std::vector<float> &points) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (points.size() % 3u != 0u) throw std::invalid_argument("points must be (m, 3)");
    const uint32_t m = uint32_t(points.size() / 3u);
    if (s.n == 0u || m == 0u) return;
    auto pts = s.device.create_buffer<float>(points.size());
    stream << pts.copy_from(points.data())
           << s.with_where(s.splat_step, channel, s.channels[channel], pts).dispatch(m) << lc::synchronize();
}

void BlockVolume::curl(lc::Stream &stream, const uint32_t faces[3], uint32_t comp, uint32_t out) {
    auto &s = *impl_;
    for (int a = 0; a < 3; ++a)
        if (s.axes.at(faces[a]) != a) throw std::invalid_argument("face channels must have axes 0, 1, 2");
    s.channels.at(out);
    if (comp > 3u) throw std::invalid_argument("curl component must be 0..3 (3 = length)");
    if (s.n == 0u) return;
    stream << s.with_where(s.curl_step, faces[0], s.channels[faces[0]], s.channels[faces[1]],
                           s.channels[faces[2]], s.backgrounds[faces[0]], s.backgrounds[faces[1]],
                           s.backgrounds[faces[2]], s.channels[out], s.blocks, comp)
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

void BlockVolume::divergence(lc::Stream &stream, const uint32_t faces[3], uint32_t out) {
    auto &s = *impl_;
    for (int a = 0; a < 3; ++a)
        if (s.axes.at(faces[a]) != a) throw std::invalid_argument("face channels must have axes 0, 1, 2");
    if (s.axes.at(out) != -1) throw std::invalid_argument("divergence goes to a center channel");
    if (s.n == 0u) return;
    stream << s.with_where(s.divergence_step, faces[0], s.channels[faces[0]], s.channels[faces[1]],
                           s.channels[faces[2]], s.backgrounds[faces[0]], s.backgrounds[faces[1]],
                           s.backgrounds[faces[2]], s.channels[out], s.blocks)
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

void BlockVolume::set_voxel_size(float h) {
    if (!(h > 0.f)) throw std::invalid_argument("voxel size must be positive");
    impl_->h = h;
}

std::vector<float> BlockVolume::read(lc::Stream &stream, uint32_t channel, const std::vector<int32_t> &points) {
    auto &s = *impl_;
    const uint32_t m = uint32_t(points.size() / 3u);
    std::vector<float> out(m);
    if (m == 0u) return out;
    auto pts = s.device.create_buffer<int32_t>(3u * m);
    auto res = s.device.create_buffer<float>(m);
    stream << pts.copy_from(points.data())
           << s.with_where(s.read_points, channel, s.channels.at(channel), s.backgrounds[channel], s.axes[channel], pts, res)
                  .dispatch(m)
           << res.copy_to(out.data()) << lc::synchronize();
    return out;
}

std::vector<float> BlockVolume::sample(lc::Stream &stream, uint32_t channel, const std::vector<float> &points) {
    auto &s = *impl_;
    const uint32_t m = uint32_t(points.size() / 3u);
    std::vector<float> out(m);
    if (m == 0u) return out;
    auto pts = s.device.create_buffer<float>(3u * m);
    auto res = s.device.create_buffer<float>(m);
    stream << pts.copy_from(points.data())
           << s.with_where(s.sample_points, channel, s.channels.at(channel), s.backgrounds[channel], s.axes[channel], pts, res)
                  .dispatch(m)
           << res.copy_to(out.data()) << lc::synchronize();
    return out;
}

void BlockVolume::map(lc::Stream &stream, uint32_t channel, uint32_t op, float a, float b) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (op > 7u) throw std::invalid_argument("unknown map operation");
    if (s.n == 0u) return;
    auto out = s.take(s.n * bv);
    stream << s.map_step(s.channels[channel], out, op, a, b).dispatch(s.n * bv) << lc::synchronize();
    s.put(s.channels[channel], std::move(out));
}

void BlockVolume::combine(lc::Stream &stream, uint32_t channel, const BlockVolume &a, uint32_t ca,
                          const BlockVolume &b, uint32_t cb, const std::vector<int32_t> &ia,
                          const std::vector<int32_t> &ib, uint32_t op, float blend, float missing,
                          bool union_region) {
    auto &s = *impl_;
    s.channels.at(channel);
    a.impl_->channels.at(ca);
    b.impl_->channels.at(cb);
    if (op > 10u) throw std::invalid_argument("unknown combine operation");
    if (ia.size() != s.n || ib.size() != s.n) throw std::invalid_argument("source slot lists must have one entry per block");
    if (s.n == 0u) return;
    auto dia = s.device.create_buffer<int>(s.n);
    auto dib = s.device.create_buffer<int>(s.n);
    auto out = s.take(s.n * bv);
    stream << dia.copy_from(ia.data()) << dib.copy_from(ib.data())
           << s.combine_step(a.impl_->channels[ca], b.impl_->channels[cb], out, dia, dib, op, blend, missing,
                             union_region ? 1u : 0u).dispatch(s.n * bv)
           << lc::synchronize();
    s.put(s.channels[channel], std::move(out));
}

void BlockVolume::clip_box(lc::Stream &stream, uint32_t channel, const float lo[3], const float hi[3]) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (s.n == 0u) return;
    auto out = s.take(s.n * bv);
    stream << s.clip_step(s.channels[channel], out, s.blocks, luisa::make_float3(lo[0], lo[1], lo[2]),
                          luisa::make_float3(hi[0], hi[1], hi[2])).dispatch(s.n * bv)
           << lc::synchronize();
    s.put(s.channels[channel], std::move(out));
}

void BlockVolume::diffuse(lc::Stream &stream, uint32_t channel, float rate) {
    auto &s = *impl_;
    s.channels.at(channel);
    dilate(stream, 1u);
    if (s.n == 0u) return;
    auto out = s.take(s.n * bv);
    stream << s.with_where(s.diffuse_step, channel, s.channels[channel], out, s.blocks, s.backgrounds[channel],
                           rate)
                  .dispatch(s.n * bv)
           << lc::synchronize();
    s.put(s.channels[channel], std::move(out));
}

void BlockVolume::filter(lc::Stream &stream, uint32_t channel, const std::vector<float> &weights, uint32_t axis) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (axis > 2u) throw std::invalid_argument("filter axis must be 0, 1 or 2");
    if (weights.size() % 2u != 1u) throw std::invalid_argument("filter needs an odd number of weights");
    if (s.n == 0u) return;
    auto w = s.device.create_buffer<float>(weights.size());
    auto out = s.take(s.n * bv);
    stream << w.copy_from(weights.data())
           << s.with_where(s.filter_step, channel, s.channels[channel], out, s.blocks, s.backgrounds[channel], w,
                           int(weights.size() / 2u), int(axis))
                  .dispatch(s.n * bv)
           << lc::synchronize();
    s.put(s.channels[channel], std::move(out));
}

void BlockVolume::wrangle(lc::Stream &stream, const std::vector<int32_t> &program, const std::vector<float> &init,
                          const std::vector<std::pair<uint32_t, int32_t>> &reads,
                          const std::vector<std::pair<uint32_t, int32_t>> &writes, const float origin[3], float h) {
    auto &s = *impl_;
    if (program.size() % 5u != 0u) throw std::invalid_argument("program must be 5 integers per instruction");
    if (init.size() != 64u) throw std::invalid_argument("init must have 64 registers");
    if (reads.size() > 8u || writes.size() > 8u) throw std::invalid_argument("at most 8 attributes read and 8 written");
    for (uint32_t i = 0; i < writes.size(); ++i)
        for (uint32_t j = i + 1; j < writes.size(); ++j)
            if (writes[i].first == writes[j].first) throw std::invalid_argument("two writes to one channel");
    for (const auto &r : reads) s.channels.at(r.first);
    for (const auto &w : writes) s.channels.at(w.first);
    if (s.n == 0u || writes.empty()) return;
    std::vector<int32_t> load_regs(8, -1), store_regs(8, -1);
    for (uint32_t i = 0; i < reads.size(); ++i) load_regs[i] = reads[i].second;
    for (uint32_t i = 0; i < writes.size(); ++i) store_regs[i] = writes[i].second;
    auto prog = s.device.create_buffer<int>(std::max<size_t>(program.size(), 1u));
    auto ini = s.device.create_buffer<float>(64u);
    auto ld = s.device.create_buffer<int>(8u);
    auto st = s.device.create_buffer<int>(8u);
    stream << prog.copy_from(program.data()) << ini.copy_from(init.data()) << ld.copy_from(load_regs.data())
           << st.copy_from(store_regs.data());
    auto dummy = s.device.create_buffer<float>(s.n * bv);
    std::vector<lc::Buffer<float>> outs;
    outs.reserve(8);
    for (uint32_t i = 0; i < 8u; ++i) outs.push_back(s.device.create_buffer<float>(i < writes.size() ? s.n * bv : 1u));
    auto in = [&](uint32_t i) -> const lc::Buffer<float> & {
        return i < reads.size() ? s.channels[reads[i].first] : dummy;
    };
    stream << s.wrangle_step(s.blocks, ini, prog, ld, st, uint32_t(program.size() / 5u),
                             luisa::make_float3(origin[0], origin[1], origin[2]), h, in(0), in(1), in(2), in(3), in(4),
                             in(5), in(6), in(7), outs[0], outs[1], outs[2], outs[3], outs[4], outs[5], outs[6],
                             outs[7])
                  .dispatch(s.n * bv)
           << lc::synchronize();
    for (uint32_t i = 0; i < writes.size(); ++i) s.channels[writes[i].first] = std::move(outs[i]);
}

void BlockVolume::curvature_flow(lc::Stream &stream, uint32_t channel, uint32_t iterations, float rate) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (s.n == 0u) return;
    for (uint32_t it = 0; it < iterations; ++it) {
        auto out = s.take(s.n * bv);
        stream << s.with_where(s.curvature_flow_step, channel, s.channels[channel], out, s.blocks, rate)
                      .dispatch(s.n * bv)
               << lc::synchronize();
        s.put(s.channels[channel], std::move(out));
    }
}

void BlockVolume::renormalize(lc::Stream &stream, uint32_t channel, uint32_t iterations) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (s.n == 0u) return;
    const auto size = s.n * bv;
    auto dist = s.device.create_buffer<float>(size);
    auto fixed = s.device.create_buffer<float>(size);
    stream << s.with_where(s.eik_seed, channel, s.channels[channel], dist, fixed, s.blocks).dispatch(size);
    auto next = s.device.create_buffer<float>(size);
    for (uint32_t it = 0; it < iterations; ++it) {
        stream << s.with_where(s.eik_step, channel, dist, fixed, next, s.blocks).dispatch(size);
        std::swap(dist, next);
    }
    auto out = s.device.create_buffer<float>(size);
    stream << s.eik_finish(s.channels[channel], dist, out).dispatch(size) << lc::synchronize();
    s.put(s.channels[channel], std::move(out));
}

void BlockVolume::extrapolate(lc::Stream &stream, uint32_t channel, uint32_t sdf, float level, uint32_t steps) {
    auto &s = *impl_;
    s.channels.at(channel);
    s.channels.at(sdf);
    if (s.n == 0u) return;
    const auto size = s.n * bv;
    auto known = s.device.create_buffer<float>(size);
    auto known_next = s.device.create_buffer<float>(size);
    auto f = s.device.create_buffer<float>(size);
    auto f_next = s.device.create_buffer<float>(size);
    stream << s.map_step(s.channels[channel], f, 0u, 1.f, 0.f).dispatch(size)           // f = copy of the channel
           << s.known_init(s.channels[sdf], known, level).dispatch(size);
    for (uint32_t it = 0; it < steps; ++it) {
        stream << s.with_where(s.extrap_step, channel, f, s.channels[sdf], known, f_next, known_next, s.blocks)
                      .dispatch(size);
        std::swap(f, f_next);
        std::swap(known, known_next);
    }
    stream << lc::synchronize();
    s.channels[channel] = std::move(f);
}

std::vector<float> BlockVolume::label_regions(lc::Stream &stream, uint32_t channel, float level) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (s.n == 0u) return {};
    const auto size = s.n * bv;
    if (size >= (1u << 24)) throw std::invalid_argument("too many voxels for float labels (16 million)");
    auto label = s.device.create_buffer<float>(size);
    auto next = s.device.create_buffer<float>(size);
    auto changed = s.device.create_buffer<uint32_t>(1u);
    stream << s.label_init(s.channels[channel], label, level).dispatch(size);
    for (uint32_t it = 0; it < size; ++it) {          // at most one pass per voxel along the longest path
        uint32_t zero = 0u, count = 0u;
        stream << changed.copy_from(&zero)
               << s.with_where(s.label_step, channel, label, next, s.blocks, changed).dispatch(size)
               << changed.copy_to(&count) << lc::synchronize();
        std::swap(label, next);
        if (count == 0u) break;
    }
    std::vector<float> host(size);
    stream << label.copy_to(host.data()) << lc::synchronize();
    return host;
}

void BlockVolume::set_channel(lc::Stream &stream, uint32_t channel, const std::vector<float> &values) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (values.size() != size_t(s.n) * bv) throw std::invalid_argument("values must have n * 512 entries");
    if (s.n == 0u) return;
    stream << s.channels[channel].view(0, s.n * bv).copy_from(values.data()) << lc::synchronize();
}

std::vector<int32_t> BlockVolume::active_bounds(lc::Stream &stream, const std::vector<uint32_t> &fields,
                                                 float tolerance) {
    auto &s = *impl_;
    for (auto c : fields) s.channels.at(c);
    if (!s.n || fields.empty()) return {};
    auto out = s.device.create_buffer<int32_t>(6u * s.n);
    std::vector<int32_t> data(6u * s.n);
    for (size_t i = 0; i < fields.size(); ++i)
        stream << s.bounds_step(s.blocks, s.channels[fields[i]], out, tolerance, uint32_t(i == 0)).dispatch(s.n);
    stream << out.copy_to(data.data()) << lc::synchronize();
    for (size_t i = 6; i < data.size(); i += 6)
        for (int a = 0; a < 3; ++a) {
            data[a] = std::min(data[a], data[i + a]);
            data[a+3] = std::max(data[a+3], data[i + a+3]);
        }
    if (data[0] >= data[3]) return {};
    data.resize(6);
    return data;
}

void BlockVolume::reframe(lc::Stream &stream, const int32_t shift[3], const int32_t size[3]) {
    auto &s = *impl_;
    if (!s.hashed || !s.bounded) throw std::invalid_argument("Reframe requires a bounded hashed volume");
    for (int a = 0; a < 3; ++a)
        if (s.blo[a] || size[a] <= 0 || std::abs(int64_t(shift[a])) > INT32_MAX / 8)
            throw std::invalid_argument("Invalid reframe extent or offset");
    std::vector<uint32_t> slots;
    std::vector<int32_t> coords;
    for (uint32_t i = 0; i < s.n; ++i) {
        int32_t p[3];
        int a = 0;
        for (; a < 3; ++a) {
            auto q = int64_t(s.host_blocks[3*i+a]) + shift[a];
            if (q < 0 || q > size[a] / 8 || s.host_blocks[3*i+a] < 0) break;
            p[a] = int32_t(q);
        }
        if (a == 3) {
            slots.push_back(i);
            coords.insert(coords.end(), p, p+3);
        }
    }
    const auto n = uint32_t(slots.size());
    if (n) {
        auto indices = s.device.create_buffer<uint32_t>(n);
        stream << indices.copy_from(slots.data()) << s.blocks.view(0, 3u*n).copy_from(coords.data());
        for (size_t c = 0; c < s.channels.size(); ++c) {
            int3 old_ext{s.bhi[0], s.bhi[1], s.bhi[2]}, new_ext{size[0], size[1], size[2]};
            if (s.axes[c] >= 0) {
                ++old_ext[s.axes[c]];
                ++new_ext[s.axes[c]];
            }
            auto dst = s.take(n * bv);
            stream << s.reframe_step(s.blocks, indices, s.channels[c], dst,
                                      int3{shift[0]*8, shift[1]*8, shift[2]*8}, old_ext, new_ext,
                                      s.backgrounds[c]).dispatch(n * bv) << lc::synchronize();
            s.put(s.channels[c], std::move(dst));
        }
    }
    s.n = n;
    s.set_hash_table(stream, std::move(coords));
    std::copy(size, size+3, s.bhi);
}

std::vector<float> BlockVolume::reduce_blocks(lc::Stream &stream, uint32_t channel) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (s.n == 0u) return {};
    auto out = s.device.create_buffer<float>(3u * s.n);
    std::vector<float> host(3u * s.n);
    stream << s.reduce_step(s.channels[channel], out).dispatch(s.n) << out.copy_to(host.data()) << lc::synchronize();
    return host;
}

namespace {
double dot_blocks(lc::Stream &stream, lc::Device &device, lc::Shader1D<FloatBuffer, FloatBuffer, FloatBuffer> &dot,
                  const FloatBuffer &u, const FloatBuffer &v, uint32_t n) {
    auto part = device.create_buffer<float>(n);
    std::vector<float> host(n);
    stream << dot(u, v, part).dispatch(n) << part.copy_to(host.data()) << lc::synchronize();
    double total = 0.0;
    for (float f : host) total += f;
    return total;
}
}  // namespace

uint32_t BlockVolume::project_cg(lc::Stream &stream, const uint32_t faces[3], uint32_t pressure, float tolerance,
                                 uint32_t max_iterations, int32_t goal, bool open_box) {
    auto &s = *impl_;
    for (int a = 0; a < 3; ++a)
        if (s.axes.at(faces[a]) != a) throw std::invalid_argument("face channels must have axes 0, 1, 2");
    s.channels.at(pressure);
    if (s.n == 0u) return 0u;
    const auto size = s.n * bv;
    auto &dev = s.device;
    if (goal >= 0) s.channels.at(uint32_t(goal));
    const uint32_t mirror = open_box ? 1u : 0u;
    auto rhs = s.take(size);
    stream << s.fill(rhs, 0u, 0.f).dispatch(size)   // voxels outside the bounds keep 0
           << s.with_where(s.divergence_step, faces[0], s.channels[faces[0]], s.channels[faces[1]], s.channels[faces[2]],
                           s.backgrounds[faces[0]], s.backgrounds[faces[1]], s.backgrounds[faces[2]], rhs, s.blocks)
                  .dispatch(size);
    if (goal >= 0) {   // lap p = div(u) - goal (the dense solver's expansion term)
        auto adjusted = s.take(size);
        stream << s.lin_step(rhs, s.channels[uint32_t(goal)], adjusted, 1.f, -1.f).dispatch(size);
        std::swap(rhs, adjusted);
        s.pool.push_back(std::move(adjusted));
    }
    auto x = dev.create_buffer<float>(size), r = dev.create_buffer<float>(size), d = dev.create_buffer<float>(size);
    auto ap = dev.create_buffer<float>(size), tmp = dev.create_buffer<float>(size);
    stream << s.lin_step(rhs, rhs, r, -1.f, 0.f).dispatch(size)        // r = b = -div
           << s.lin_step(r, r, d, 1.f, 0.f).dispatch(size)             // d = r
           << s.lin_step(r, r, x, 0.f, 0.f).dispatch(size);            // x = 0
    double rs = dot_blocks(stream, dev, s.dot_step, r, r, s.n);
    const double target = double(tolerance) * double(tolerance) * std::max(rs, 1e-300);
    uint32_t it = 0;
    for (; it < max_iterations && rs > target; ++it) {
        stream << s.with_where(s.laplace_step, pressure, d, tmp, s.blocks, mirror).dispatch(size);
        stream << s.lin_step(tmp, tmp, ap, 1.f, 0.f).dispatch(size);     // ap = -laplacian(d) (positive definite)
        const double dap = dot_blocks(stream, dev, s.dot_step, d, ap, s.n);
        const float alpha = float(rs / std::max(dap, 1e-300));
        stream << s.lin_step(x, d, tmp, 1.f, alpha).dispatch(size);
        std::swap(x, tmp);
        stream << s.lin_step(r, ap, tmp, 1.f, -alpha).dispatch(size);
        std::swap(r, tmp);
        const double rs_new = dot_blocks(stream, dev, s.dot_step, r, r, s.n);
        const float beta = float(rs_new / rs);
        stream << s.lin_step(r, d, tmp, 1.f, beta).dispatch(size);
        std::swap(d, tmp);
        rs = rs_new;
    }
    FloatBuffer out[3] = {s.take(size), s.take(size), s.take(size)};
    for (int a = 0; a < 3; ++a)
        stream << s.with_where(s.grad_sub_step, faces[a], s.channels[faces[a]], x, out[a], s.blocks, a, mirror)
                      .dispatch(size);
    stream << lc::synchronize();   // the kernels still read the old face buffers: only now may they be replaced
    for (int a = 0; a < 3; ++a) s.put(s.channels[faces[a]], std::move(out[a]));
    s.put(s.channels[pressure], std::move(x));
    return it;
}

uint32_t BlockVolume::potential_flow(lc::Stream &stream, uint32_t sdf, const uint32_t faces[3], uint32_t pressure,
                                     const float velocity[3], float tolerance, uint32_t max_iterations) {
    auto &s = *impl_;
    for (int a = 0; a < 3; ++a)
        if (s.axes.at(faces[a]) != a) throw std::invalid_argument("face channels must have axes 0, 1, 2");
    s.channels.at(sdf);
    s.channels.at(pressure);
    if (s.n == 0u) return 0u;
    const auto size = s.n * bv;
    auto &dev = s.device;
    auto mark = dev.create_buffer<float>(size);
    auto rhs = dev.create_buffer<float>(size);
    stream << s.solid_mark(s.channels[sdf], mark).dispatch(size)
           << s.with_where(s.pf_div_step, pressure, mark, rhs, s.blocks,
                           luisa::make_float3(velocity[0], velocity[1], velocity[2])).dispatch(size);
    auto x = dev.create_buffer<float>(size), r = dev.create_buffer<float>(size), d = dev.create_buffer<float>(size);
    auto ap = dev.create_buffer<float>(size), tmp = dev.create_buffer<float>(size);
    stream << s.lin_step(rhs, rhs, r, -1.f, 0.f).dispatch(size) << s.lin_step(r, r, d, 1.f, 0.f).dispatch(size)
           << s.lin_step(r, r, x, 0.f, 0.f).dispatch(size);
    double rs = dot_blocks(stream, dev, s.dot_step, r, r, s.n);
    const double target = double(tolerance) * double(tolerance) * std::max(rs, 1e-300);
    uint32_t it = 0;
    for (; it < max_iterations && rs > target; ++it) {
        stream << s.with_where(s.pf_laplace_step, pressure, mark, d, tmp, s.blocks).dispatch(size);
        stream << s.lin_step(tmp, tmp, ap, 1.f, 0.f).dispatch(size);
        const double dap = dot_blocks(stream, dev, s.dot_step, d, ap, s.n);
        const float alpha = float(rs / std::max(dap, 1e-300));
        stream << s.lin_step(x, d, tmp, 1.f, alpha).dispatch(size);
        std::swap(x, tmp);
        stream << s.lin_step(r, ap, tmp, 1.f, -alpha).dispatch(size);
        std::swap(r, tmp);
        const double rs_new = dot_blocks(stream, dev, s.dot_step, r, r, s.n);
        const float beta = float(rs_new / rs);
        stream << s.lin_step(r, d, tmp, 1.f, beta).dispatch(size);
        std::swap(d, tmp);
        rs = rs_new;
    }
    FloatBuffer out[3] = {s.take(size), s.take(size), s.take(size)};
    for (int a = 0; a < 3; ++a)
        stream << s.with_where(s.pf_vel_step, faces[a], mark, x, out[a], s.blocks, a, velocity[a]).dispatch(size);
    stream << lc::synchronize();   // the kernels still read the old buffers: replace them only after
    for (int a = 0; a < 3; ++a) s.put(s.channels[faces[a]], std::move(out[a]));
    s.put(s.channels[pressure], std::move(x));
    return it;
}

void BlockVolume::convolve(lc::Stream &stream, uint32_t src, uint32_t dst, const std::vector<float> &weights,
                           uint32_t radius) {
    auto &s = *impl_;
    s.channels.at(src);
    s.channels.at(dst);
    const uint32_t size = 2u * radius + 1u;
    if (radius == 0u || weights.size() != size * size * size)
        throw std::invalid_argument("convolve needs (2 r + 1)^3 weights with r >= 1");
    if (s.n == 0u) return;
    auto w = s.device.create_buffer<float>(weights.size());
    auto out = s.take(s.n * bv);
    stream << w.copy_from(weights.data())
           << s.with_where(s.convolve_step, src, s.channels[src], out, s.blocks, s.backgrounds[src], w, int(radius))
                  .dispatch(s.n * bv)
           << lc::synchronize();
    s.put(s.channels[dst], std::move(out));
}

void BlockVolume::median(lc::Stream &stream, uint32_t channel, uint32_t radius) {
    auto &s = *impl_;
    s.channels.at(channel);
    if (radius > 2u) throw std::invalid_argument("median radius must be at most 2");
    if (s.n == 0u) return;
    auto out = s.take(s.n * bv);
    stream << s.with_where(s.median_step, channel, s.channels[channel], out, s.blocks, s.backgrounds[channel],
                           int(radius))
                  .dispatch(s.n * bv)
           << lc::synchronize();
    s.put(s.channels[channel], std::move(out));
}

void BlockVolume::gas_burn(lc::Stream &stream, const uint32_t cells[4], const float time[4], const float outputs[4],
                           const float smoke[4], const float cop_flame[4], const float expansion_range[2]) {
    auto &s = *impl_;
    for (int a = 0; a < 4; ++a) s.channels.at(cells[a]);
    if (s.n == 0u) return;
    auto f4 = [](const float *p) { return luisa::make_float4(p[0], p[1], p[2], p[3]); };
    stream << s.with_where(s.gas_burn_step, cells[0], s.blocks, s.channels[cells[0]], s.channels[cells[1]],
                           s.channels[cells[2]], s.channels[cells[3]], f4(time), f4(outputs), f4(smoke), f4(cop_flame),
                           luisa::make_float2(expansion_range[0], expansion_range[1]))
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

void BlockVolume::gas_source(lc::Stream &stream, const uint32_t cells[4], const uint32_t src[4], float dt,
                             bool is_rate, uint32_t mask) {
    auto &s = *impl_;
    for (int a = 0; a < 4; ++a) {
        s.channels.at(cells[a]);
        s.channels.at(src[a]);
    }
    if (s.n == 0u) return;
    stream << s.with_where(s.gas_source_step, cells[0], s.blocks, s.channels[cells[0]], s.channels[cells[1]],
                           s.channels[cells[2]], s.channels[cells[3]], s.channels[src[0]], s.channels[src[1]],
                           s.channels[src[2]], s.channels[src[3]], dt, is_rate ? 1u : 0u, mask)
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

void BlockVolume::gas_buoyancy(lc::Stream &stream, uint32_t v, uint32_t temperature, uint32_t density, float dt,
                               float buoyancy, float weight) {
    auto &s = *impl_;
    s.channels.at(v);
    s.channels.at(temperature);
    s.channels.at(density);
    if (s.n == 0u) return;
    stream << s.with_where(s.gas_buoyancy_step, temperature, s.blocks, s.channels[v], s.channels[temperature],
                           s.channels[density], s.backgrounds[temperature], s.backgrounds[density], dt, buoyancy,
                           weight)
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

void BlockVolume::gas_clear_solids(lc::Stream &stream, const uint32_t cells[4], uint32_t sdf) {
    auto &s = *impl_;
    for (int a = 0; a < 4; ++a) s.channels.at(cells[a]);
    s.channels.at(sdf);
    if (s.n == 0u) return;
    stream << s.with_where(s.gas_solid_step, sdf, s.blocks, s.channels[cells[0]], s.channels[cells[1]],
                           s.channels[cells[2]], s.channels[cells[3]], s.channels[sdf])
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

void BlockVolume::gas_wall_faces(lc::Stream &stream, uint32_t face, uint32_t axis, uint32_t sdf) {
    auto &s = *impl_;
    s.channels.at(face);
    s.channels.at(sdf);
    if (axis > 2u) throw std::invalid_argument("axis must be 0, 1 or 2");
    if (s.n == 0u) return;
    stream << s.with_where(s.gas_wall_step, sdf, s.blocks, s.channels[face], s.channels[sdf], s.backgrounds[sdf],
                           int(axis))
                  .dispatch(s.n * bv)
           << lc::synchronize();
}

void BlockVolume::gas_advect(lc::Stream &stream, const uint32_t cells[4], const uint32_t faces[3], float dt_over_h,
                             bool midpoint) {
    auto &s = *impl_;
    for (int a = 0; a < 4; ++a) s.channels.at(cells[a]);
    for (int a = 0; a < 3; ++a) {
        s.channels.at(faces[a]);
        if (s.axes.at(faces[a]) != a) throw std::invalid_argument("face channels must have axes 0, 1, 2");
    }
    if (s.n == 0u) return;
    const uint32_t size = s.n * bv;
    FloatBuffer out[7] = {s.take(size), s.take(size), s.take(size), s.take(size), s.take(size), s.take(size), s.take(size)};
    stream << s.with_where(s.gas_advect_step, cells[0], s.blocks, s.channels[cells[0]], s.channels[cells[1]],
                           s.channels[cells[2]], s.channels[cells[3]], s.channels[faces[0]], s.channels[faces[1]],
                           s.channels[faces[2]], out[0], out[1], out[2], out[3], out[4], out[5], out[6], dt_over_h,
                           midpoint ? 1u : 0u)
                  .dispatch(size)
           << lc::synchronize();
    for (int a = 0; a < 4; ++a) s.put(s.channels[cells[a]], std::move(out[a]));
    for (int a = 0; a < 3; ++a) s.put(s.channels[faces[a]], std::move(out[4 + a]));
}

void BlockVolume::advect(lc::Stream &stream, uint32_t channel, const uint32_t velocity[3], float dt) {
    auto &s = *impl_;
    s.channels.at(channel);
    for (int a = 0; a < 3; ++a) s.channels.at(velocity[a]);
    dilate(stream, 1u);
    if (s.n == 0u) return;
    auto out = s.take(s.n * bv);
    stream << s.with_where(s.advect_step, channel, s.channels[channel], out, s.channels[velocity[0]],
                           s.channels[velocity[1]], s.channels[velocity[2]], s.blocks, s.backgrounds[channel], dt)
                  .dispatch(s.n * bv)
           << lc::synchronize();
    s.put(s.channels[channel], std::move(out));
}

void BlockVolume::download(lc::Stream &stream, std::vector<int32_t> &coords,
                           std::vector<std::vector<float>> &channels, std::vector<int32_t> &page) {
    auto &s = *impl_;
    coords.assign(3u * s.n, 0);
    channels.assign(s.channels.size(), std::vector<float>(size_t(s.n) * bv));
    page.assign(s.pages, -1);   // 哈希页表时 pages = 表容量
    if (s.n > 0u) {
        stream << s.blocks.view(0, 3u * s.n).copy_to(coords.data());
        for (size_t c = 0; c < s.channels.size(); ++c)
            stream << s.channels[c].view(0, bv * s.n).copy_to(channels[c].data());
    }
    stream << s.page.view().copy_to(page.data()) << lc::synchronize();
}

}  // namespace luisa_kernels
