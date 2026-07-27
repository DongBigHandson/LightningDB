#pragma once

#include <cstddef>
#include "executor/operator/operator.h"
#include "storage/table/table.h"

namespace lightningdb {

// GPU Scan 算子：从 Table 逐 chunk 读取，每列做 CPU→GPU→CPU round-trip。
// M5 简化版：数据拷到 GPU 再拷回 host，验证 GPU 路径打通。
// M6+ 会优化为数据常驻 GPU。
//
// STRING 列不做 GPU round-trip（M5 不支持变长类型在 GPU 上），直接引用原列。
// 数值列（INT32/INT64/FLOAT/DOUBLE）做 round-trip。
class GpuScanOperator : public Operator {
public:
    GpuScanOperator(Table* table, Schema output_schema);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

private:
    Table* table_;
    Schema output_schema_;
    size_t current_chunk_idx_ = 0;
};

}  // namespace lightningdb
