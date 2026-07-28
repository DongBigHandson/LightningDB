#pragma once

// 锁页主机内存（Pinned Host Memory）RAII 包装模板。
// 基于 cudaMallocHost / cudaFreeHost，提供移动语义（禁止拷贝）。
//
// 背景：
//   普通 new/malloc 分配的 pageable memory 在 H2D 拷贝时，CUDA 驱动需要
//   先将其拷贝到内部 staging buffer 再 DMA，带宽受限（约 16GB/s）。
//   cudaMallocHost 分配的 pinned memory 可被 GPU 直接 DMA 访问，
//   H2D/D2H 带宽可达 20-25GB/s（PCIe 4.0 x16 理论 32GB/s）。
//
// 设计说明：
//   - 不走内存池（cudaMallocHost 本身就是直接分配，无池化复用需求）
//   - 与 GpuBuffer 风格保持一致：RAII + 移动语义 + 禁止拷贝
//   - resize 策略：n > size_ 时重新分配；n <= size_ 时不缩容（避免频繁分配）
//
// 用法：
//   PinnedHostBuffer<int64_t> buf(1000);        // 分配 1000 个 int64_t
//   buf.data()[0] = 42;                          // 直接读写
//   buf.resize(2000);                            // 扩容到 2000
//   PinnedHostBuffer<int64_t> other = std::move(buf);  // 移动语义

#include <cstddef>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>

namespace lightningdb {

template<typename T>
class PinnedHostBuffer {
public:
    PinnedHostBuffer() : ptr_(nullptr), size_(0) {}

    // 分配 n 个元素的锁页主机内存。
    // n == 0 时不分配，返回空 buffer（与 GpuBuffer 语义一致）。
    explicit PinnedHostBuffer(size_t n) : ptr_(nullptr), size_(0) {
        if (n == 0) return;
        void* raw = nullptr;
        cudaError_t err = cudaMallocHost(&raw, n * sizeof(T), cudaHostAllocDefault);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("PinnedHostBuffer cudaMallocHost failed: ") +
                cudaGetErrorString(err) +
                " (bytes=" + std::to_string(n * sizeof(T)) + ")");
        }
        ptr_ = static_cast<T*>(raw);
        size_ = n;
    }

    ~PinnedHostBuffer() {
        if (ptr_) {
            // 析构中抛异常会 terminate，仅忽略错误
            cudaFreeHost(ptr_);
        }
    }

    // 禁止拷贝
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    // 允许移动
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_) cudaFreeHost(ptr_);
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

    // 调整容量：如果 n > size_，重新分配；否则不缩容（避免频繁分配）。
    // 重新分配后原有数据不保留（与 GpuBuffer::copy_from_host 的扩容语义一致）。
    void resize(size_t n) {
        if (n <= size_) return;  // 不缩容
        // 释放旧内存
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            size_ = 0;
        }
        if (n == 0) return;
        void* raw = nullptr;
        cudaError_t err = cudaMallocHost(&raw, n * sizeof(T), cudaHostAllocDefault);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("PinnedHostBuffer::resize cudaMallocHost failed: ") +
                cudaGetErrorString(err) +
                " (bytes=" + std::to_string(n * sizeof(T)) + ")");
        }
        ptr_ = static_cast<T*>(raw);
        size_ = n;
    }

private:
    T* ptr_;
    size_t size_;
};

}  // namespace lightningdb
