#pragma once

// M7 GPU Hash Join 共享数据结构与 kernel 声明
//
// 本头文件包含 V1/V2 共享的数据结构与 kernel 声明。
// Kernel 定义在 hash_join_common.cu 中（避免 V1/V2 重复定义）。
//
// 设计要点：
//   - 开放寻址法 + 分离链式（separate chaining）支持一对多匹配
//   - 每个 slot 存储 (key, head)，head 指向该 key 的 build row 链表头
//   - build_next[i] 数组记录 build row i 的下一个同 key 行（-1 表示链尾）
//   - 使用 atomicCAS 占用空 slot，atomicExch 维护链表头（保证并发正确性）
//   - 负载因子 50%（num_slots = num_build * 2）
//   - NULL 用 INT64_MIN 表示，build/probe 都跳过 NULL key
//
// 参考：HeavyDB BaselineHashTable（open-addressing + Murmur + 线性探测，50% 负载因子）

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace lightningdb {

// Hash 表中的 slot 结构
struct HashSlot {
    int64_t key;    // EMPTY_KEY = INT64_MIN 表示空 slot
    int32_t head;   // build row 链表头索引，-1 表示空链
};

constexpr int64_t kEmptyKey = INT64_MIN;  // 空槽 / NULL key 标记
constexpr int32_t kNullRight = -1;        // LEFT JOIN 未命中时的 right_idx

// MurmurHash3 finalizer 变种（64-bit → 32-bit）
// 参考 HeavyDB 的 BaselineHashTable hash 函数。
// __device__ 函数可以放在头文件中（CUDA 对 __device__ 函数有特殊处理，
// 不会导致 ODR 冲突）。
__device__ __forceinline__ uint32_t hash_func(int64_t key) {
    uint64_t k = static_cast<uint64_t>(key);
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return static_cast<uint32_t>(k);
}

// ===================== Build Kernel（声明）=====================
// 定义在 hash_join_common.cu 中
__global__ void build_hash_table_kernel(
    const int64_t* __restrict__ build_keys,
    size_t num_build,
    HashSlot* __restrict__ slots,
    int32_t* __restrict__ build_next,
    size_t num_slots);

// ===================== Probe Kernels（声明）=====================
// Probe 分两阶段（避免预分配过大 buffer）：
//   1. count_kernel：每个 probe 线程统计自己的匹配数，atomicAdd 到全局 counter
//   2. write_kernel：每个 probe 线程重新探测，atomicAdd 获取输出位置，写入 (left_idx, right_idx)

// INNER JOIN
__global__ void probe_count_kernel_inner(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    size_t* __restrict__ out_count);

// LEFT JOIN
__global__ void probe_count_kernel_left(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    size_t* __restrict__ out_count);

// INNER JOIN write
__global__ void probe_write_kernel_inner(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    int64_t* __restrict__ out_left_idx,
    int64_t* __restrict__ out_right_idx,
    size_t* __restrict__ out_count);

// LEFT JOIN write
__global__ void probe_write_kernel_left(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    int64_t* __restrict__ out_left_idx,
    int64_t* __restrict__ out_right_idx,
    size_t* __restrict__ out_count);

// ===================== 辅助函数 =====================

// 计算 kernel launch 参数
inline void compute_join_launch_params(size_t n, int block_size, size_t& grid_size) {
    grid_size = (n + block_size - 1) / block_size;
}

}  // namespace lightningdb
