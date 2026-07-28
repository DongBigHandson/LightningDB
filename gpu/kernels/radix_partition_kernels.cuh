#pragma once

// Task 1 (gpu-comprehensive-expansion): Radix Partition Hash Join
//
// 本头文件包含 Radix Partition 所需的 CUDA kernel：
//   1. radix_count_kernel  —— 第一遍：统计每个分区的元素数
//   2. radix_scatter_kernel —— 第二遍：按分区号 scatter 到输出数组
//   3. partitioned_probe_count_kernel —— 每个 block 处理一个分区，统计匹配数
//   4. partitioned_probe_write_kernel  —— 每个 block 处理一个分区，写出匹配对
//
// 分区策略：按 hash_func(key) 的高 8 位分到 256 个分区（默认 num_partitions=256）。
// 用 hash 高位而非 key 高位，可避免 key 聚集时数据倾斜。
//
// 注意：本头文件含 __global__ kernel 定义，仅由 gpu_hash_join_v2.cu 单独包含，
// 避免重复定义导致的 ODR 冲突（与 hash_join_v2.cuh 同样的模式）。

#include <cstdint>
#include <cstddef>
#include <vector>
#include <cuda_runtime.h>
#include "gpu/kernels/hash_join_common.cuh"

namespace lightningdb {

// ===================== Radix Partition Kernels =====================

// 第一遍 kernel：统计每分区元素数（atomicAdd 到 d_part_counts）
// 跳过 NULL key（kEmptyKey），NULL 不参与分区与 join。
__global__ void radix_count_kernel(
    const int64_t* __restrict__ keys,
    int n,
    int* __restrict__ part_counts,
    int num_partitions)
{
    int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t key = keys[i];
    if (key == kEmptyKey) return;  // 跳过 NULL
    // hash 高 8 位作为分区号
    uint32_t h = hash_func(key);
    int p = static_cast<int>(h >> 24) % num_partitions;
    atomicAdd(&part_counts[p], 1);
}

// 第二遍 kernel：按分区号 scatter 写入输出
// d_part_write_ptrs 初始化为 0（0-based 计数器），write_idx = part_offsets[p] + pos
__global__ void radix_scatter_kernel(
    const int64_t* __restrict__ keys, const int64_t* __restrict__ values, int n,
    const int* __restrict__ part_offsets, int* __restrict__ part_write_ptrs,
    int64_t* __restrict__ out_keys, int64_t* __restrict__ out_values,
    int num_partitions)
{
    int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t key = keys[i];
    if (key == kEmptyKey) return;  // 跳过 NULL
    uint32_t h = hash_func(key);
    int p = static_cast<int>(h >> 24) % num_partitions;
    // part_write_ptrs[p] 是 0-based 计数器，pos 是该分区内第 pos 个元素
    int pos = atomicAdd(&part_write_ptrs[p], 1);
    int write_idx = part_offsets[p] + pos;
    out_keys[write_idx] = key;
    out_values[write_idx] = values[i];
}

// ===================== 分区 Probe Kernels =====================
// 每个 block 处理一个分区：block p 探测分区 p 的 hash 表。
// 设计要点：
//   - grid 维度 = num_partitions，一个 block 对应一个分区
//   - block 内线程协作处理该分区的所有 probe 行
//   - 通过 probe_offsets / build_offsets / slot_offsets 定位各分区数据
//   - 写 kernel 直接写出全局行索引（通过 probe_part_idx / build_part_idx remap）
//
// 相比逐分区串行 launch 256 个 kernel，本设计单次 launch 即覆盖所有分区，
// 显著降低 kernel launch 开销，同时保持每分区独立的 cache 局部性。

// Count kernel（模板：IsLeftJoin 区分 INNER / LEFT）
template <bool IsLeftJoin>
__global__ void partitioned_probe_count_kernel(
    const int64_t* __restrict__ probe_part_keys,
    const int* __restrict__ probe_offsets,
    const HashSlot* __restrict__ all_slots,
    const int32_t* __restrict__ all_build_next,
    const int* __restrict__ slot_offsets,
    const int* __restrict__ build_offsets,
    const int* __restrict__ num_slots_per,
    int num_partitions,
    size_t* __restrict__ out_count)
{
    int p = blockIdx.x;
    if (p >= num_partitions) return;
    int probe_start = probe_offsets[p];
    int probe_end = probe_offsets[p + 1];
    if (probe_start >= probe_end) return;
    int num_slots = num_slots_per[p];
    if (num_slots <= 0) {
        // 该分区无 build 数据：INNER JOIN 无匹配；LEFT JOIN 每 probe 行计 1
        if constexpr (IsLeftJoin) {
            for (int i = probe_start + threadIdx.x; i < probe_end; i += blockDim.x) {
                if (probe_part_keys[i] != kEmptyKey) {
                    atomicAdd(out_count, 1ULL);
                }
            }
        }
        return;
    }
    const HashSlot* slots = all_slots + slot_offsets[p];
    const int32_t* build_next = all_build_next + build_offsets[p];

    for (int i = probe_start + threadIdx.x; i < probe_end; i += blockDim.x) {
        int64_t key = probe_part_keys[i];
        if (key == kEmptyKey) continue;  // NULL 不参与
        uint32_t h = hash_func(key) % num_slots;
        bool hit = false;
        while (true) {
            int64_t slot_key = slots[h].key;
            if (slot_key == kEmptyKey) break;  // 未命中
            if (slot_key == key) {
                int32_t cur = slots[h].head;
                while (cur != -1) {
                    atomicAdd(out_count, 1ULL);
                    cur = build_next[cur];
                }
                hit = true;
                break;
            }
            h = (h + 1) % num_slots;
        }
        if constexpr (IsLeftJoin) {
            if (!hit) atomicAdd(out_count, 1ULL);  // LEFT JOIN 未命中计 1
        }
    }
}

// Write kernel（模板：IsLeftJoin 区分 INNER / LEFT）
// out_left_idx / out_right_idx 直接写全局行索引：
//   - left = probe_part_idx[i]（原始 probe 行号）
//   - right = build_part_idx[build_offsets[p] + cur]（原始 build 行号）
//   - LEFT JOIN 未命中写 kNullRight
template <bool IsLeftJoin>
__global__ void partitioned_probe_write_kernel(
    const int64_t* __restrict__ probe_part_keys,
    const int64_t* __restrict__ probe_part_idx,
    const int* __restrict__ probe_offsets,
    const HashSlot* __restrict__ all_slots,
    const int32_t* __restrict__ all_build_next,
    const int64_t* __restrict__ build_part_idx,
    const int* __restrict__ slot_offsets,
    const int* __restrict__ build_offsets,
    const int* __restrict__ num_slots_per,
    int num_partitions,
    int64_t* __restrict__ out_left_idx,
    int64_t* __restrict__ out_right_idx,
    size_t* __restrict__ out_count)
{
    int p = blockIdx.x;
    if (p >= num_partitions) return;
    int probe_start = probe_offsets[p];
    int probe_end = probe_offsets[p + 1];
    if (probe_start >= probe_end) return;
    int num_slots = num_slots_per[p];
    if (num_slots <= 0) {
        if constexpr (IsLeftJoin) {
            for (int i = probe_start + threadIdx.x; i < probe_end; i += blockDim.x) {
                int64_t key = probe_part_keys[i];
                if (key == kEmptyKey) continue;
                size_t pos = atomicAdd(out_count, 1ULL);
                out_left_idx[pos] = probe_part_idx[i];
                out_right_idx[pos] = kNullRight;
            }
        }
        return;
    }
    const HashSlot* slots = all_slots + slot_offsets[p];
    const int32_t* build_next = all_build_next + build_offsets[p];

    for (int i = probe_start + threadIdx.x; i < probe_end; i += blockDim.x) {
        int64_t key = probe_part_keys[i];
        if (key == kEmptyKey) continue;
        uint32_t h = hash_func(key) % num_slots;
        bool hit = false;
        while (true) {
            int64_t slot_key = slots[h].key;
            if (slot_key == kEmptyKey) break;  // 未命中
            if (slot_key == key) {
                int32_t cur = slots[h].head;
                while (cur != -1) {
                    size_t pos = atomicAdd(out_count, 1ULL);
                    out_left_idx[pos] = probe_part_idx[i];
                    // cur 是分区内局部 build 索引，通过 build_part_idx remap 为全局 build 行号
                    out_right_idx[pos] = build_part_idx[build_offsets[p] + cur];
                    cur = build_next[cur];
                }
                hit = true;
                break;
            }
            h = (h + 1) % num_slots;
        }
        if constexpr (IsLeftJoin) {
            if (!hit) {
                size_t pos = atomicAdd(out_count, 1ULL);
                out_left_idx[pos] = probe_part_idx[i];
                out_right_idx[pos] = kNullRight;
            }
        }
    }
}

// ===================== Host 端编排函数 =====================

// 两遍法 radix partition 的 host 端编排（static 内部链接，仅 gpu_hash_join_v2.cu 使用）
//
// 输入：d_keys[n], d_values[n]（device）
// 输出：d_part_keys[n], d_part_values[n]（device，预分配），d_part_offsets[num_partitions+1]（device，预分配）
// 返回：host 端 offsets（vector<int>，size = num_partitions+1），便于调用方计算 per-partition 参数
//
// 内部分配临时 buffer（counts / write_ptrs），完成后释放。
static std::vector<int> radix_partition(
    const int64_t* d_keys, const int64_t* d_values, int n,
    int64_t* d_part_keys, int64_t* d_part_values,
    int* d_part_offsets,
    int num_partitions = 256)
{
    // 空输入：所有分区偏移为 0
    if (n <= 0) {
        std::vector<int> zeros(num_partitions + 1, 0);
        if (num_partitions + 1 > 0) {
            cudaMemcpy(d_part_offsets, zeros.data(),
                       (num_partitions + 1) * sizeof(int), cudaMemcpyHostToDevice);
        }
        return zeros;
    }

    // 1. 分配并清零 counts
    int* d_counts = nullptr;
    cudaMalloc(&d_counts, num_partitions * sizeof(int));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemsetAsync(d_counts, 0, num_partitions * sizeof(int));
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 2. 第一遍：count
    int block_size = 256;
    int grid = (n + block_size - 1) / block_size;
    radix_count_kernel<<<grid, block_size>>>(
        d_keys, n, d_counts, num_partitions);
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 3. CPU 前缀和得到 offsets[0..num_partitions]（exclusive scan）
    std::vector<int> host_counts(num_partitions);
    cudaMemcpy(host_counts.data(), d_counts,
               num_partitions * sizeof(int), cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    std::vector<int> host_offsets(num_partitions + 1, 0);
    for (int i = 0; i < num_partitions; i++) {
        host_offsets[i + 1] = host_offsets[i] + host_counts[i];
    }

    // 拷贝 offsets 到 device
    cudaMemcpy(d_part_offsets, host_offsets.data(),
               (num_partitions + 1) * sizeof(int), cudaMemcpyHostToDevice);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 4. 初始化 write_ptrs = 0（0-based 计数器，kernel 内部用 part_offsets[p] + pos 计算写入位置）
    int* d_write_ptrs = nullptr;
    cudaMalloc(&d_write_ptrs, num_partitions * sizeof(int));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemsetAsync(d_write_ptrs, 0, num_partitions * sizeof(int));
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 5. 第二遍：scatter
    radix_scatter_kernel<<<grid, block_size>>>(
        d_keys, d_values, n,
        d_part_offsets, d_write_ptrs,
        d_part_keys, d_part_values, num_partitions);
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    cudaFree(d_counts);
    cudaFree(d_write_ptrs);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    return host_offsets;
}

}  // namespace lightningdb
