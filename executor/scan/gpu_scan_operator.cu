#include "executor/scan/gpu_scan_operator.h"

#include <vector>
#include "gpu/memory/gpu_buffer.cuh"
#include "gpu/memory/gpu_column.cuh"

namespace lightningdb {

GpuScanOperator::GpuScanOperator(Table* table, Schema output_schema)
    : table_(table), output_schema_(std::move(output_schema)) {}

// 辅助：对数值列做 CPU→GPU→CPU round-trip，返回新列
template<typename T>
static std::unique_ptr<Column> gpu_roundtrip_typed(const Column* src) {
    const auto* typed = static_cast<const TypedColumn<T>*>(src);
    size_t n = typed->size();

    // 拷到 GPU
    GpuColumn gpu_col = GpuColumn::from_column(src);

    // 拷回 host
    auto result = std::make_unique<TypedColumn<T>>();
    result->reserve(n);
    std::vector<T> buffer(n);
    gpu_col.copy_to_host(buffer.data());
    for (T v : buffer) {
        result->append(v);
    }
    return result;
}

Batch GpuScanOperator::next() {
    // 所有 chunk 读完后返回空 batch
    if (current_chunk_idx_ >= table_->chunk_count()) {
        return Batch();
    }
    const auto& chunk = table_->chunks()[current_chunk_idx_];
    current_chunk_idx_++;

    std::vector<Column*> cols;
    std::vector<std::unique_ptr<Column>> owned;
    cols.reserve(chunk->column_count());
    owned.reserve(chunk->column_count());

    for (size_t i = 0; i < chunk->column_count(); i++) {
        Column* src = chunk->column(i);
        switch (src->type()) {
            case TypeId::INT32: {
                auto col = gpu_roundtrip_typed<int32_t>(src);
                cols.push_back(col.get());
                owned.push_back(std::move(col));
                break;
            }
            case TypeId::INT64: {
                auto col = gpu_roundtrip_typed<int64_t>(src);
                cols.push_back(col.get());
                owned.push_back(std::move(col));
                break;
            }
            case TypeId::FLOAT: {
                auto col = gpu_roundtrip_typed<float>(src);
                cols.push_back(col.get());
                owned.push_back(std::move(col));
                break;
            }
            case TypeId::DOUBLE: {
                auto col = gpu_roundtrip_typed<double>(src);
                cols.push_back(col.get());
                owned.push_back(std::move(col));
                break;
            }
            case TypeId::STRING:
                // STRING 列直接引用原列，不做 GPU round-trip
                cols.push_back(src);
                break;
        }
    }

    Batch b;
    b.num_rows = chunk->row_count();
    b.columns = std::move(cols);
    b.schema = output_schema_;
    b.owned = std::move(owned);
    return b;
}

void GpuScanOperator::reset() {
    current_chunk_idx_ = 0;
}

}  // namespace lightningdb
