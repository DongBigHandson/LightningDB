#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>
#include "gpu/memory/gpu_memory_pool.cuh"

// CHECK_CUDA_ERROR 宏：在每次 CUDA API 调用后检查错误。
// 放在 .cuh 中因为 GpuBuffer 的内联方法需要它。
// 注意：仅适用于 cudaGetLastError 这种"粘滞"错误模型的 API（如 cudaMemcpy）；
// cudaMallocAsync/cudaFreeAsync 通过返回值直接报错，由 GpuMemoryPool 内部处理。
#ifndef LIGHTNINGDB_CHECK_CUDA_ERROR
#define LIGHTNINGDB_CHECK_CUDA_ERROR() do { \
    cudaError_t err = cudaGetLastError(); \
    if (err != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA error: ") + \
            cudaGetErrorString(err) + " at " + __FILE__ + ":" + \
            std::to_string(__LINE__)); \
    } \
} while(0)
#endif

namespace lightningdb {

// GPU 内存 RAII 包装模板。
// 基于 GpuMemoryPool（cudaMallocAsync/cudaFreeAsync + cudaMemPool），提供移动语义（禁止拷贝）。
// 内存池在进程级复用空闲块，O(1) 取用，避免每次向驱动真实申请显存的开销。
//
// 所有分配/拷贝接口都支持可选的 cudaStream_t 参数（默认 0 = 默认 stream），
// 用于双缓冲流水线场景下的异步分配/拷贝；默认参数保持向后兼容。
//
// 用法：
//   GpuBuffer<int64_t> buf(1000);                       // 分配 1000 个 int64_t（默认 stream）
//   buf.copy_from_host(host_ptr, 1000);                 // 从 host 拷贝（默认 stream，同步语义）
//   buf.copy_to_host(host_ptr);                         // 拷回 host
//   cudaStream_t s = GpuStreamManager::instance().get_stream(0);
//   GpuBuffer<int64_t> buf2(1000, s);                   // 绑定到 stream 0 异步分配
//   buf2.copy_from_host(host_ptr, 1000, s);             // 异步拷贝，需后续同步
template<typename T>
class GpuBuffer {
public:
    GpuBuffer() : ptr_(nullptr), size_(0) {}

    // 分配 n 个元素的 GPU 内存（通过内存池）。
    // stream 参数透传给 cudaMallocAsync；默认 0 = 默认 stream，保持向后兼容。
    explicit GpuBuffer(size_t n, cudaStream_t stream = 0) : size_(n) {
        ptr_ = static_cast<T*>(GpuMemoryPool::instance().allocate(n * sizeof(T), stream));
    }

    ~GpuBuffer() {
        if (ptr_) {
            // 析构时无法获知分配时的 stream，使用默认 stream 释放。
            // cudaFreeAsync 在默认 stream 上等价于同步释放，对内存池语义安全。
            GpuMemoryPool::instance().deallocate(ptr_);
        }
    }

    // 禁止拷贝
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    // 允许移动
    GpuBuffer(GpuBuffer&& other) noexcept : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    GpuBuffer& operator=(GpuBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_) GpuMemoryPool::instance().deallocate(ptr_);
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return size_; }

    // 从 host 拷贝到 device。如果 n > 当前容量会重新分配（走内存池）。
    // stream 参数：异步拷贝绑定的 stream，默认 0 = 默认 stream（保持向后兼容）。
    // 注意：传非 0 stream 时拷贝异步，调用方需自行同步 stream 后再使用 device 数据。
    void copy_from_host(const T* host_data, size_t n, cudaStream_t stream = 0) {
        if (n > size_) {
            if (ptr_) {
                GpuMemoryPool::instance().deallocate(ptr_);
            }
            ptr_ = static_cast<T*>(GpuMemoryPool::instance().allocate(n * sizeof(T), stream));
            size_ = n;
        }
        cudaMemcpyAsync(ptr_, host_data, n * sizeof(T), cudaMemcpyHostToDevice, stream);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
    }

    // 从 device 拷贝到 host。
    // stream 参数：异步拷贝绑定的 stream，默认 0 = 默认 stream（保持向后兼容）。
    // 注意：传非 0 stream 时拷贝异步，调用方需自行同步 stream 后再读取 host 数据。
    void copy_to_host(T* host_data, cudaStream_t stream = 0) const {
        cudaMemcpyAsync(host_data, ptr_, size_ * sizeof(T), cudaMemcpyDeviceToHost, stream);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
    }

private:
    T* ptr_;
    size_t size_;
};

}  // namespace lightningdb
