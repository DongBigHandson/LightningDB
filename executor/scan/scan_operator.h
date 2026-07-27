#pragma once

#include <cstddef>
#include "executor/operator/operator.h"
#include "storage/table/table.h"

namespace lightningdb {

// Scan 算子：从 Table 逐 chunk 读取，每次 next() 返回一个 chunk 作为 Batch。
// Batch 的 columns 直接引用 Table 的 chunk 列（不拷贝），owned 为空。
// 依赖 Table 在查询期间存活（Catalog 持有 Table）。
class ScanOperator : public Operator {
public:
    ScanOperator(Table* table, Schema output_schema);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

private:
    Table* table_;
    Schema output_schema_;
    size_t current_chunk_idx_ = 0;
};

}  // namespace lightningdb
