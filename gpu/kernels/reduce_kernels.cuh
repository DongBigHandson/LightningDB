#pragma once

// ============================================================
// reduce_kernels.cuh —— CUB DeviceReduce 原语封装（Task 2: Q1 标量聚合）
//
// Q1 场景（SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount)
// FROM orders，无 GROUP BY 无 Filter）当前走 perfect_hash_agg_kernel
// （value_range=1），10M 行 → 10M 次 atomicAdd 争用，耗时 ~44ms。
//
// 本文件封装 NVIDIA 官方 CUB 库的 cub::DeviceReduce::Sum/Min/Max，
// 享受 CUB 三层层级归约优化（向量化 → Warp Shuffle → Shared Memory），
// 将 Q1 kernel 耗时从 ~30ms 降到 <10ms。
//
// 接口模式（two-stage allocation，CUB 官方推荐）：
//   1. 先传 d_temp_storage=nullptr 查询所需临时存储大小
//   2. 分配临时存储（建议走 GpuMemoryPool::allocate 复用显存池）
//   3. 再传真实临时存储指针执行 reduction
//
// agg_kinds 枚举（与 agg_kernels.cuh / gpu_agg_operator.cu 一致）：
//   0=SUM, 1=COUNT, 2=AVG, 3=MIN, 4=MAX
// ============================================================

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

namespace lightningdb {

// ============================================================
// SUM 归约：d_in[n] -> d_out[1]
// ============================================================

// 查询 SUM reduction 所需的临时存储字节数。
// n = 输入元素个数。调用方拿到 temp_bytes 后分配临时存储，再调 gpu_reduce_sum。
inline cudaError_t gpu_reduce_sum_temp_size(int n, size_t* temp_bytes) {
    // 临时占位指针（CUB 仅用来查询大小，不会解引用）
    int64_t* d_in_null = nullptr;
    int64_t* d_out_null = nullptr;
    return cub::DeviceReduce::Sum(nullptr, *temp_bytes, d_in_null, d_out_null, n);
}

// 执行 SUM reduction。
// d_temp_storage: 临时存储（通过 gpu_reduce_sum_temp_size 查询大小后分配）
// temp_storage_bytes: d_temp_storage 的实际字节数（必须 >= 查询值）
// stream: CUDA stream（与 chunk 流水线复用 stream）
inline cudaError_t gpu_reduce_sum(const int64_t* d_in, int64_t* d_out, int n,
                                  void* d_temp_storage, size_t temp_storage_bytes,
                                  cudaStream_t stream = 0) {
    return cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes,
                                  d_in, d_out, n, stream);
}

// ============================================================
// MIN 归约：d_in[n] -> d_out[1]
// ============================================================

inline cudaError_t gpu_reduce_min_temp_size(int n, size_t* temp_bytes) {
    int64_t* d_in_null = nullptr;
    int64_t* d_out_null = nullptr;
    return cub::DeviceReduce::Min(nullptr, *temp_bytes, d_in_null, d_out_null, n);
}

inline cudaError_t gpu_reduce_min(const int64_t* d_in, int64_t* d_out, int n,
                                  void* d_temp_storage, size_t temp_storage_bytes,
                                  cudaStream_t stream = 0) {
    return cub::DeviceReduce::Min(d_temp_storage, temp_storage_bytes,
                                  d_in, d_out, n, stream);
}

// ============================================================
// MAX 归约：d_in[n] -> d_out[1]
// ============================================================

inline cudaError_t gpu_reduce_max_temp_size(int n, size_t* temp_bytes) {
    int64_t* d_in_null = nullptr;
    int64_t* d_out_null = nullptr;
    return cub::DeviceReduce::Max(nullptr, *temp_bytes, d_in_null, d_out_null, n);
}

inline cudaError_t gpu_reduce_max(const int64_t* d_in, int64_t* d_out, int n,
                                  void* d_temp_storage, size_t temp_storage_bytes,
                                  cudaStream_t stream = 0) {
    return cub::DeviceReduce::Max(d_temp_storage, temp_storage_bytes,
                                  d_in, d_out, n, stream);
}

// ============================================================
// 辅助：一次性查询 Sum/Min/Max 三种 reduction 的最大临时存储大小。
// 调用方只需分配一次临时存储即可复用于 Sum/Min/Max（CUB 三者临时大小相近，
// 取 max 保证安全）。
// ============================================================
inline cudaError_t gpu_reduce_temp_size_max(int n, size_t* temp_bytes) {
    size_t sum_bytes = 0, min_bytes = 0, max_bytes = 0;
    cudaError_t err = gpu_reduce_sum_temp_size(n, &sum_bytes);
    if (err != cudaSuccess) return err;
    err = gpu_reduce_min_temp_size(n, &min_bytes);
    if (err != cudaSuccess) return err;
    err = gpu_reduce_max_temp_size(n, &max_bytes);
    if (err != cudaSuccess) return err;
    *temp_bytes = sum_bytes > min_bytes ? sum_bytes : min_bytes;
    if (max_bytes > *temp_bytes) *temp_bytes = max_bytes;
    return cudaSuccess;
}

}  // namespace lightningdb
