// M7 GPU Hash Join 共享 kernel 定义
//
// 本文件包含 V1/V2 共享的 __global__ kernel 定义。
// 单独成 .cu 文件以避免 V1/V2 重复包含导致的 ODR 冲突。

#include "gpu/kernels/hash_join_common.cuh"

namespace lightningdb {

// ===================== Build Kernel =====================

// Build hash table kernel：每个线程处理一个 build row。
// 使用开放寻址 + 分离链式：
//   1. 计算 hash → 线性探测找到空 slot 或同 key slot
//   2. 若空 slot：atomicCAS 占用，然后 atomicExch 把自己 prepend 到链表头
//   3. 若同 key slot：直接 atomicExch prepend 到链表头
//
// 并发正确性：atomicExch 保证无论线程顺序如何，链表都是完整的（顺序可能不同）。
__global__ void build_hash_table_kernel(
    const int64_t* __restrict__ build_keys,
    size_t num_build,
    HashSlot* __restrict__ slots,
    int32_t* __restrict__ build_next,
    size_t num_slots)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_build) return;

    int64_t key = build_keys[i];
    if (key == kEmptyKey) return;  // 跳过 NULL key

    uint32_t h = hash_func(key) % num_slots;
    constexpr uint64_t EMPTY_U = static_cast<uint64_t>(kEmptyKey);

    while (true) {
        // atomicCAS 尝试占用空 slot（64-bit 用 unsigned long long 重载）
        uint64_t old_key = atomicCAS(
            reinterpret_cast<unsigned long long*>(&slots[h].key),
            EMPTY_U,
            static_cast<uint64_t>(key));

        if (old_key == EMPTY_U || static_cast<int64_t>(old_key) == key) {
            // 占用成功（空 slot）或找到同 key slot
            // atomicExch 把自己 prepend 到链表头
            int32_t old_head = atomicExch(&slots[h].head, static_cast<int32_t>(i));
            build_next[i] = old_head;
            return;
        }
        // 冲突：线性探测
        h = (h + 1) % num_slots;
    }
}

// ===================== Probe Kernels =====================

// Probe count kernel（INNER JOIN）
__global__ void probe_count_kernel_inner(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    size_t* __restrict__ out_count)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_probe) return;

    int64_t key = probe_keys[i];
    if (key == kEmptyKey) return;

    uint32_t h = hash_func(key) % num_slots;
    while (true) {
        int64_t slot_key = slots[h].key;
        if (slot_key == kEmptyKey) return;  // 未命中
        if (slot_key == key) {
            int32_t cur = slots[h].head;
            while (cur != -1) {
                atomicAdd(out_count, 1ULL);
                cur = build_next[cur];
            }
            return;
        }
        h = (h + 1) % num_slots;
    }
}

// Probe count kernel（LEFT JOIN）
__global__ void probe_count_kernel_left(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    size_t* __restrict__ out_count)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_probe) return;

    int64_t key = probe_keys[i];
    if (key == kEmptyKey) return;

    uint32_t h = hash_func(key) % num_slots;
    while (true) {
        int64_t slot_key = slots[h].key;
        if (slot_key == kEmptyKey) break;  // 未命中
        if (slot_key == key) {
            int32_t cur = slots[h].head;
            while (cur != -1) {
                atomicAdd(out_count, 1ULL);
                cur = build_next[cur];
            }
            return;
        }
        h = (h + 1) % num_slots;
    }
    // LEFT JOIN：未命中也计 1 行
    atomicAdd(out_count, 1ULL);
}

// Probe write kernel（INNER JOIN）
__global__ void probe_write_kernel_inner(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    int64_t* __restrict__ out_left_idx,
    int64_t* __restrict__ out_right_idx,
    size_t* __restrict__ out_count)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_probe) return;

    int64_t key = probe_keys[i];
    if (key == kEmptyKey) return;

    uint32_t h = hash_func(key) % num_slots;
    while (true) {
        int64_t slot_key = slots[h].key;
        if (slot_key == kEmptyKey) return;
        if (slot_key == key) {
            int32_t cur = slots[h].head;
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

// Probe write kernel（LEFT JOIN）
__global__ void probe_write_kernel_left(
    const int64_t* __restrict__ probe_keys,
    size_t num_probe,
    const HashSlot* __restrict__ slots,
    const int32_t* __restrict__ build_next,
    size_t num_slots,
    int64_t* __restrict__ out_left_idx,
    int64_t* __restrict__ out_right_idx,
    size_t* __restrict__ out_count)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_probe) return;

    int64_t key = probe_keys[i];
    if (key == kEmptyKey) return;

    uint32_t h = hash_func(key) % num_slots;
    while (true) {
        int64_t slot_key = slots[h].key;
        if (slot_key == kEmptyKey) break;  // 未命中
        if (slot_key == key) {
            int32_t cur = slots[h].head;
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
