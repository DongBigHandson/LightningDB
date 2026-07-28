#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include "storage/column/column.h"
#include "storage/table/schema.h"

namespace lightningdb {

// GPU 上的列数据封装。
// 持有一块 GPU 内存（通过 GpuMemoryPool 分配，底层 cudaMallocAsync），记录类型和元素个数。
// 替代 cuDF column 的最简实现。
//
// 注意：此类的方法实现需要 CUDA 运行时 API，
// 所以只能在 .cu 文件中使用（或包含在 .cuh 中被 .cu 引用）。
class GpuColumn {
public:
    GpuColumn() = default;
    ~GpuColumn();

    // 禁止拷贝，允许移动
    GpuColumn(const GpuColumn&) = delete;
    GpuColumn& operator=(const GpuColumn&) = delete;
    GpuColumn(GpuColumn&& other) noexcept;
    GpuColumn& operator=(GpuColumn&& other) noexcept;

    TypeId type() const { return type_; }
    size_t size() const { return size_; }        // 元素个数（行数）
    size_t byte_size() const { return byte_size_; }  // 总字节数

    // 获取 data 指针（类型擦除）
    void* data() { return data_; }
    const void* data() const { return data_; }

    // 获取 typed data 指针
    template<typename T>
    T* typed_data() { return static_cast<T*>(data_); }
    template<typename T>
    const T* typed_data() const { return static_cast<const T*>(data_); }

    // 从 host Column 拷贝到 GPU（数值类型）。
    // STRING 类型在 M5 不支持 GPU 拷贝，抛异常。
    static GpuColumn from_column(const Column* col);

    // 从 device 拷贝到 host（需调用方提供足够大的缓冲区）
    void copy_to_host(void* host_data) const;

    // 分配指定类型和大小的 GPU 内存
    void allocate(TypeId type, size_t num_elements);

private:
    TypeId type_ = TypeId::INT32;
    size_t size_ = 0;       // 元素个数
    size_t byte_size_ = 0;  // 总字节数
    void* data_ = nullptr;
};

}  // namespace lightningdb
