#pragma once

// GPU 内存池：基于 NVIDIA 官方 cudaMemPool / cudaMallocAsync / cudaFreeAsync API。
// 替代每次 cudaMalloc/cudaFree 直接向驱动申请显存的开销（单次约 10-100μs）。
// 内存池在进程级复用空闲块，O(1) 取用；超过 release threshold 的空闲块归还驱动。
//
// 设计说明：
// - 使用 cudaDeviceGetDefaultMemPool 获取设备默认池（CUDA 11.2+），不自研池
// - 默认池由 CUDA runtime 管理生命周期，进程结束自动回收，无需显式销毁
// - 单例（Meyers singleton），C++11 保证线程安全的静态局部初始化
// - cudaMallocAsync/cudaFreeAsync 通过返回值直接报错，不能用 cudaGetLastError 宏

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>

namespace lightningdb {

class GpuMemoryPool {
public:
    // 获取单例实例。首次调用时初始化默认 cudaMemPool 并配置 release threshold。
    static GpuMemoryPool& instance() {
        static GpuMemoryPool inst;
        return inst;
    }

    // 从内存池分配 bytes 字节 GPU 内存，绑定到指定 stream。
    // bytes == 0 时返回 nullptr（不报错，与 cudaMalloc 语义一致）。
    // 分配失败抛 std::runtime_error。
    void* allocate(size_t bytes, cudaStream_t stream = 0) {
        if (bytes == 0) return nullptr;
        void* ptr = nullptr;
        cudaError_t err = cudaMallocAsync(&ptr, bytes, stream);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("GpuMemoryPool::allocate cudaMallocAsync failed: ") +
                cudaGetErrorString(err) +
                " (bytes=" + std::to_string(bytes) + ")");
        }
        // 正常情况下 cudaMallocAsync 成功时 ptr 非空，做防御性检查
        if (ptr == nullptr) {
            throw std::runtime_error(
                "GpuMemoryPool::allocate returned nullptr without error (bytes=" +
                std::to_string(bytes) + ")");
        }
        return ptr;
    }

    // 把内存归还池，绑定到分配时的同一 stream 以保证时序正确。
    // ptr == nullptr 时无操作。释放失败不抛异常（可能从析构函数调用），
    // 仅打印 stderr 警告。
    void deallocate(void* ptr, cudaStream_t stream = 0) {
        if (ptr == nullptr) return;
        cudaError_t err = cudaFreeAsync(ptr, stream);
        if (err != cudaSuccess) {
            // 析构中抛异常会 terminate，仅记录到 stderr
            std::fprintf(stderr,
                         "GpuMemoryPool::deallocate cudaFreeAsync failed: %s\n",
                         cudaGetErrorString(err));
        }
    }

    // 获取底层 cudaMemPool 句柄（供高级用法/测试使用）
    cudaMemPool_t handle() const { return pool_; }

private:
    GpuMemoryPool() : pool_(nullptr) {
        // 1. 获取当前设备的默认内存池
        int dev = 0;
        cudaError_t err = cudaGetDevice(&dev);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("GpuMemoryPool init: cudaGetDevice failed: ") +
                cudaGetErrorString(err));
        }
        err = cudaDeviceGetDefaultMemPool(&pool_, dev);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("GpuMemoryPool init: cudaDeviceGetDefaultMemPool failed: ") +
                cudaGetErrorString(err));
        }

        // 2. 设置 release threshold = 1GB：超过此值的空闲块归还驱动，
        //    低于此值的空闲块保留在池中供下次分配 O(1) 复用
        uint64_t threshold = static_cast<uint64_t>(1) << 30;  // 1 GB
        err = cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &threshold);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("GpuMemoryPool init: cudaMemPoolSetAttribute(releaseThreshold) failed: ") +
                cudaGetErrorString(err));
        }
    }

    ~GpuMemoryPool() {
        // 默认池由 CUDA runtime 管理，进程结束时自动回收。
        // 不调用 cudaMemPoolDestroy(pool_)——默认池所有权属于 runtime。
    }

    // 禁止拷贝和移动（单例）
    GpuMemoryPool(const GpuMemoryPool&) = delete;
    GpuMemoryPool& operator=(const GpuMemoryPool&) = delete;
    GpuMemoryPool(GpuMemoryPool&&) = delete;
    GpuMemoryPool& operator=(GpuMemoryPool&&) = delete;

    cudaMemPool_t pool_;
};

}  // namespace lightningdb
