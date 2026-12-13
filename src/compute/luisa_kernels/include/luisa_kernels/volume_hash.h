#pragma once
// 统一 volume 的哈希页表（docs/volume.md 第 3.2、7 节）：块坐标 → 槽位的开放寻址表，线性探测。
//
// 表里只存槽位（int32，-1 = 空），不存键：查找时用槽位去块表取块坐标比较。
// GPU 上只读；第一版每次改拓扑后在主机侧重建（规格第 7 节），所以没有删除和并发插入。
// 这个头文件不依赖 LuisaCompute：kernel 里的 hash_block 必须和这里的 hash_block 逐位一致，
// 两边用同一个公式（murmur3 的 fmix32），主机侧测试见 tests/host/test_volume_hash.cpp。

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace luisa_kernels {

// 三个块坐标混成 32 位。结果按 uint32 回绕乘法，和 DSL 里的 uint 运算一致。
inline uint32_t hash_block(int32_t x, int32_t y, int32_t z) {
    uint32_t h = uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t(z) * 83492791u;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

// 表容量：2 的幂，装载率不超过 1/2，至少 64（保证探测一定遇到空位）。
inline uint32_t hash_capacity(uint32_t blocks) {
    uint64_t cap = 64u;
    while (cap < 2ull * blocks) cap <<= 1u;
    if (cap > (1ull << 30)) throw std::length_error("too many blocks for the hash page table");
    return uint32_t(cap);
}

// 按块表 coords（3 * n 个 int32，槽位 = 下标）建表。块重复时抛 std::invalid_argument。
inline std::vector<int32_t> build_hash_table(const std::vector<int32_t> &coords, uint32_t capacity) {
    const uint32_t n = uint32_t(coords.size() / 3u);
    if (capacity == 0u || (capacity & (capacity - 1u)) != 0u || capacity < 2u * n)
        throw std::invalid_argument("capacity must be a power of two, at least twice the block count");
    std::vector<int32_t> table(capacity, -1);
    const uint32_t mask = capacity - 1u;
    for (uint32_t s = 0; s < n; ++s) {
        const int32_t *b = &coords[3u * s];
        uint32_t h = hash_block(b[0], b[1], b[2]) & mask;
        while (table[h] >= 0) {
            const int32_t *o = &coords[3u * uint32_t(table[h])];
            if (o[0] == b[0] && o[1] == b[1] && o[2] == b[2]) throw std::invalid_argument("duplicate block");
            h = (h + 1u) & mask;
        }
        table[h] = int32_t(s);
    }
    return table;
}

// 主机侧查找（测试用）：返回槽位，没有则 -1。
inline int32_t find_hash(const std::vector<int32_t> &table, const std::vector<int32_t> &coords, int32_t x, int32_t y,
                         int32_t z) {
    const uint32_t mask = uint32_t(table.size()) - 1u;
    uint32_t h = hash_block(x, y, z) & mask;
    while (table[h] >= 0) {
        const int32_t *o = &coords[3u * uint32_t(table[h])];
        if (o[0] == x && o[1] == y && o[2] == z) return table[h];
        h = (h + 1u) & mask;
    }
    return -1;
}

}  // namespace luisa_kernels
