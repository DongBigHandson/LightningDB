#include "executor/scan/gpu_scan_operator.h"

#include <vector>

#include "storage/column/column.h"

namespace lightningdb {

GpuScanOperator::GpuScanOperator(Table* table, Schema output_schema)
    : table_(table), output_schema_(std::move(output_schema)) {}

GpuScanOperator::GpuScanOperator(Table* table, Schema output_schema,
                                 GpuBufferPool* buffer_pool,
                                 bool use_residency,
                                 uint32_t table_id)
    : table_(table),
      output_schema_(std::move(output_schema)),
      buffer_pool_(buffer_pool),
      use_residency_(use_residency),
      table_id_(table_id) {}

// Task 2 (gpu-data-residency): 首次 next() 时把所有 INT64 列加载到 GpuBufferPool。
// - 非驻留模式（use_residency_=false）直接返回，走原 H2D 路径
// - 已驻留（命中）跳过，避免重复 H2D
// - 未驻留（未命中）调用 load_column 触发 H2D + 入池
// - 当前 GpuBufferPool API 仅支持 int64_t*，非 INT64 列暂不驻留（走原路径）
void GpuScanOperator::ensure_resident() {
    if (!use_residency_ || residency_loaded_) return;
    residency_loaded_ = true;

    GpuBufferPool& pool = buffer_pool_ ? *buffer_pool_ : GpuBufferPool::instance();
    const size_t col_count = output_schema_.column_count();
    for (size_t c = 0; c < col_count; c++) {
        TypeId t = output_schema_.column(c).type;
        // 当前 GpuBufferPool API 仅支持 int64_t*，只对 INT64 列做驻留。
        // 其他类型（INT32/FLOAT/DOUBLE/STRING）走原 H2D 路径。
        if (t != TypeId::INT64) continue;

        // 已驻留则跳过（命中，更新 last_access）
        if (pool.get_column_gpu_ptr(table_id_, static_cast<uint32_t>(c)) != nullptr) {
            continue;
        }

        // 拼接整列 host 数据后 load_column（未命中 → 触发 H2D）
        // Table::get_column 跨所有 chunk 拼出完整列
        auto full_col = table_->get_column(c);
        const auto* ic = static_cast<Int64Column*>(full_col.get());
        pool.load_column(table_id_, static_cast<uint32_t>(c),
                         ic->data(), ic->size());
    }
}

Batch GpuScanOperator::next() {
    // 首次 next() 时触发整列驻留（若启用）
    if (current_chunk_idx_ == 0) {
        ensure_resident();
    }

    // 所有 chunk 读完后返回空 batch
    if (current_chunk_idx_ >= table_->chunk_count()) {
        return Batch();
    }
    const auto& chunk = table_->chunks()[current_chunk_idx_];
    current_chunk_idx_++;

    // 直接引用 chunk 的列指针，不做拷贝。
    // 下游 GPU 算子（GpuFilter/GpuAgg）会自行用 GpuColumn::from_column 做 H2D，
    // 这里若再 round-trip 反而浪费 ~200ms（10M 行实测）。
    // Task 3 (gpu-data-residency) 将在 GpuAggOperator 中检测 GpuBufferPool，
    // 若列已驻留则直接用 GPU 指针跳过 H2D。
    std::vector<Column*> cols;
    cols.reserve(chunk->column_count());
    for (size_t i = 0; i < chunk->column_count(); i++) {
        cols.push_back(chunk->column(i));
    }

    Batch b;
    b.num_rows = chunk->row_count();
    b.columns = std::move(cols);
    b.schema = output_schema_;
    // owned 留空：引用 Table 的 chunk 列
    return b;
}

void GpuScanOperator::reset() {
    current_chunk_idx_ = 0;
    // 重置后允许下次 Scan 重新检测驻留（通常池中已驻留，会直接命中）
    residency_loaded_ = false;
}

}  // namespace lightningdb
