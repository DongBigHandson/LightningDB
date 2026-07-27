#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>

// CHECK_CUDA_ERROR 宏：在每次 CUDA API 调用后检查错误。
// 放在 .cuh 中因为 GpuBuffer 的内联方法需要它。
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
// 基于 cudaMalloc/cudaFree，提供移动语义（禁止拷贝）。
// 替代 RMM 的最简实现，M5 阶段够用。
//
// 用法：
//   GpuBuffer<int64_t> buf(1000);        // 分配 1000 个 int64_t
//   buf.copy_from_host(host_ptr, 1000);  // 从 host 拷贝
//   buf.copy_to_host(host_ptr);          // 拷回 host
template<typename T>
class GpuBuffer {
public:
    GpuBuffer() : ptr_(nullptr), size_(0) {}

    // 分配 n 个元素的 GPU 内存
    explicit GpuBuffer(size_t n) : size_(n) {
        cudaMalloc(&ptr_, n * sizeof(T));
        LIGHTNINGDB_CHECK_CUDA_ERROR();
    }

    ~GpuBuffer() {
        if (ptr_) {
            cudaFree(ptr_);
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
            if (ptr_) cudaFree(ptr_);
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

    // 从 host 拷贝到 device。如果 n > 当前容量会重新分配。
    void copy_from_host(const T* host_data, size_t n) {
        if (n > size_) {
            if (ptr_) {
                cudaFree(ptr_);
                LIGHTNINGDB_CHECK_CUDA_ERROR();
            }
            cudaMalloc(&ptr_, n * sizeof(T));
            LIGHTNINGDB_CHECK_CUDA_ERROR();
            size_ = n;
        }
        cudaMemcpy(ptr_, host_data, n * sizeof(T), cudaMemcpyHostToDevice);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
    }

    // 从 device 拷贝到 host
    void copy_to_host(T* host_data) const {
        cudaMemcpy(host_data, ptr_, size_ * sizeof(T), cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
    }

private:
    T* ptr_;
    size_t size_;
};

}  // namespace lightningdb
