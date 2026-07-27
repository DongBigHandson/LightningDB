#pragma once

// M7 GPU Hash Join V2：Shared Memory 优化版
//
// 优化思路：
//   1. 把 hash table 整体加载到 shared memory
//   2. block 内所有线程协作加载（cooperative load）
//   3. probe 时直接读 shared memory（避免 global memory 延迟）
//
// 适用条件：
//   - hash table 适合放进 shared memory（num_slots * sizeof(HashSlot) ≤ max_smem）
//   - SM 12.0 (Blackwell) 默认 48KB，opt-in 可到 100KB+
//   - 默认阈值：MAX_SHARED_MEM_SLOTS = 8000 slots（约 96KB），build_size ≤ 4000 rows
//
// 当 hash table 太大（超出 shared memory 限制）时，V2 自动 fallback 到 V1
// 的 global memory probe。这意味着大 build side 下 V2 ≈ V1。
//
// 收益预期：
//   - 小 build side（1K-4K rows）：probe kernel 快 1.2-2x（shared memory latency 远低于 global）
//   - 大 build side：fallback 到 V1，无收益
//
// 注：使用 dynamic shared memory（extern __shared__），launch 时指定大小。
//     需要通过 cudaFuncSetAttribute opt-in 到 > 48KB 的 shared memory。

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include "gpu/kernels/hash_join_common.cuh"

namespace lightningdb {

// V2 优化阈值在 gpu_hash_join_v2.h 中定义（kV2MaxSharedSlots）

// Probe count kernel with shared memory（INNER JOIN）
// 与 V1 的 probe_count_kernel_inner 逻辑一致，但 hash table 在 shared memory
__global__ void probe_count_kernel_shared_inner(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ global_slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    size_t* __restrict__ out_count);

// Probe count kernel with shared memory（LEFT JOIN）
__global__ void probe_count_kernel_shared_left(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ global_slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    size_t* __restrict__ out_count);

// Probe write kernel with shared memory（INNER JOIN）
__global__ void probe_write_kernel_shared_inner(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ global_slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    int64_t* __restrict__ out_left_idx,
    int64_t* __restrict__ out_right_idx,
    size_t* __restrict__ out_count);

// Probe write kernel with shared memory（LEFT JOIN）
__global__ void probe_write_kernel_shared_left(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ global_slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    int64_t* __restrict__ out_left_idx,
    int64_t* __restrict__ out_right_idx,
    size_t* __restrict__ out_count);

// ===================== 实现 =====================

// 协作加载 hash table 到 shared memory，然后 probe
// 使用 dynamic shared memory：extern __shared__ HashSlot shared_slots[]
// 大小由 launch 第三个参数指定

__global__ void probe_count_kernel_shared_inner(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ global_slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    size_t* __restrict__ out_count)
{
    // 动态 shared memory
    extern __shared__ HashSlot shared_slots[];

    // 1. 协作加载 hash table 到 shared memory
    for (size_t i = threadIdx.x; i < num_slots; i += blockDim.x) {
        shared_slots[i] = global_slots[i];
    }
    __syncthreads();

    // 2. 每个 thread 处理一个 probe row
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_probe) return;

    int64_t key = probe_keys[i];
    if (key == kEmptyKey) return;

    uint32_t h = hash_func(key) % num_slots;
    while (true) {
        int64_t slot_key = shared_slots[h].key;
        if (slot_key == kEmptyKey) return;
        if (slot_key == key) {
            int32_t cur = shared_slots[h].head;
            while (cur != -1) {
                atomicAdd(out_count, 1ULL);
                cur = build_next[cur];
            }
            return;
        }
        h = (h + 1) % num_slots;
    }
}

__global__ void probe_count_kernel_shared_left(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ global_slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    size_t* __restrict__ out_count)
{
    extern __shared__ HashSlot shared_slots[];

    for (size_t i = threadIdx.x; i < num_slots; i += blockDim.x) {
        shared_slots[i] = global_slots[i];
    }
    __syncthreads();

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_probe) return;

    int64_t key = probe_keys[i];
    if (key == kEmptyKey) return;

    uint32_t h = hash_func(key) % num_slots;
    while (true) {
        int64_t slot_key = shared_slots[h].key;
        if (slot_key == kEmptyKey) break;
        if (slot_key == key) {
            int32_t cur = shared_slots[h].head;
            while (cur != -1) {
                atomicAdd(out_count, 1ULL);
                cur = build_next[cur];
            }
            return;
        }
        h = (h + 1) % num_slots;
    }
    // LEFT JOIN 未命中
    atomicAdd(out_count, 1ULL);
}

__global__ void probe_write_kernel_shared_inner(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ global_slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    int64_t* __restrict__ out_left_idx,
    int64_t* __restrict__ out_right_idx,
    size_t* __restrict__ out_count)
{
    extern __shared__ HashSlot shared_slots[];

    for (size_t i = threadIdx.x; i < num_slots; i += blockDim.x) {
        shared_slots[i] = global_slots[i];
    }
    __syncthreads();

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_probe) return;

    int64_t key = probe_keys[i];
    if (key == kEmptyKey) return;

    uint32_t h = hash_func(key) % num_slots;
    while (true) {
        int64_t slot_key = shared_slots[h].key;
        if (slot_key == kEmptyKey) return;
        if (slot_key == key) {
            int32_t cur = shared_slots[h].head;
            while (cur != -1) {
                size_t pos = atomicAdd(out_count, 1ULL);
                out_left_idx[pos] = static_cast<int64_t>(i);
                out_right_idx[pos] = static_cast<int64_t>(cur);
                cur = build_next[cur];
            }
            return;
        }
        h = (h + 1) % num_slots;
    }
}

__global__ void probe_write_kernel_shared_left(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ global_slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    int64_t* __restrict__ out_left_idx,
    int64_t* __restrict__ out_right_idx,
    size_t* __restrict__ out_count)
{
    extern __shared__ HashSlot shared_slots[];

    for (size_t i = threadIdx.x; i < num_slots; i += blockDim.x) {
        shared_slots[i] = global_slots[i];
    }
    __syncthreads();

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_probe) return;

    int64_t key = probe_keys[i];
    if (key == kEmptyKey) return;

    uint32_t h = hash_func(key) % num_slots;
    while (true) {
        int64_t slot_key = shared_slots[h].key;
        if (slot_key == kEmptyKey) break;
        if (slot_key == key) {
            int32_t cur = shared_slots[h].head;
            while (cur != -1) {
                size_t pos = atomicAdd(out_count, 1ULL);
                out_left_idx[pos] = static_cast<int64_t>(i);
                out_right_idx[pos] = static_cast<int64_t>(cur);
                cur = build_next[cur];
            }
            return;
        }
        h = (h + 1) % num_slots;
    }
    // LEFT JOIN 未命中
    size_t pos = atomicAdd(out_count, 1ULL);
    out_left_idx[pos] = static_cast<int64_t>(i);
    out_right_idx[pos] = kNullRight;
}

}  // namespace lightningdb
