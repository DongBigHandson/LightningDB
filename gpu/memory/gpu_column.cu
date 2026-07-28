#include "gpu/memory/gpu_column.cuh"

#include <stdexcept>
#include "gpu/memory/gpu_buffer.cuh"

namespace lightningdb {

GpuColumn::~GpuColumn() {
    if (data_) {
        GpuMemoryPool::instance().deallocate(data_);
    }
}

GpuColumn::GpuColumn(GpuColumn&& other) noexcept
    : type_(other.type_), size_(other.size_),
      byte_size_(other.byte_size_), data_(other.data_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.byte_size_ = 0;
}

GpuColumn& GpuColumn::operator=(GpuColumn&& other) noexcept {
    if (this != &other) {
        if (data_) GpuMemoryPool::instance().deallocate(data_);
        type_ = other.type_;
        size_ = other.size_;
        byte_size_ = other.byte_size_;
        data_ = other.data_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.byte_size_ = 0;
    }
    return *this;
}

void GpuColumn::allocate(TypeId type, size_t num_elements) {
    if (data_) {
        GpuMemoryPool::instance().deallocate(data_);
        data_ = nullptr;
    }
    type_ = type;
    size_ = num_elements;
    size_t elem_size = type_size(type);
    if (elem_size == 0) {
        throw std::runtime_error("GpuColumn::allocate: variable-length type not supported");
    }
    byte_size_ = num_elements * elem_size;
    data_ = GpuMemoryPool::instance().allocate(byte_size_);
}

GpuColumn GpuColumn::from_column(const Column* col) {
    GpuColumn gpu_col;
    TypeId t = col->type();
    size_t n = col->size();

    switch (t) {
        case TypeId::INT32: {
            gpu_col.allocate(t, n);
            const auto* typed = static_cast<const Int32Column*>(col);
            cudaMemcpy(gpu_col.data(), typed->data(), n * sizeof(int32_t),
                       cudaMemcpyHostToDevice);
            break;
        }
        case TypeId::INT64: {
            gpu_col.allocate(t, n);
            const auto* typed = static_cast<const Int64Column*>(col);
            cudaMemcpy(gpu_col.data(), typed->data(), n * sizeof(int64_t),
                       cudaMemcpyHostToDevice);
            break;
        }
        case TypeId::FLOAT: {
            gpu_col.allocate(t, n);
            const auto* typed = static_cast<const FloatColumn*>(col);
            cudaMemcpy(gpu_col.data(), typed->data(), n * sizeof(float),
                       cudaMemcpyHostToDevice);
            break;
        }
        case TypeId::DOUBLE: {
            gpu_col.allocate(t, n);
            const auto* typed = static_cast<const DoubleColumn*>(col);
            cudaMemcpy(gpu_col.data(), typed->data(), n * sizeof(double),
                       cudaMemcpyHostToDevice);
            break;
        }
        case TypeId::STRING:
            throw std::runtime_error(
                "GpuColumn::from_column: STRING type not supported on GPU in M5");
    }
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    return gpu_col;
}

void GpuColumn::copy_to_host(void* host_data) const {
    cudaMemcpy(host_data, data_, byte_size_, cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();
}

}  // namespace lightningdb
