#include "executor/scan/scan_operator.h"

#include <vector>

namespace lightningdb {

ScanOperator::ScanOperator(Table* table, Schema output_schema)
    : table_(table), output_schema_(std::move(output_schema)) {}

Batch ScanOperator::next() {
    // 所有 chunk 读完后返回空 batch 表示结束
    if (current_chunk_idx_ >= table_->chunk_count()) {
        return Batch();
    }
    const auto& chunk = table_->chunks()[current_chunk_idx_];
    current_chunk_idx_++;

    // 直接引用 chunk 的列指针，不做拷贝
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

void ScanOperator::reset() {
    current_chunk_idx_ = 0;
}

}  // namespace lightningdb
