#pragma once

#include <memory>
#include "executor/operator/operator.h"
#include "sql/plan/logical_plan.h"

namespace lightningdb {

// GPU Filter 算子：拉取 child 的 batch，用自写 CUDA kernel 计算 mask，
// 再用 thrust::exclusive_scan + 自写 scatter_kernel 做 stream compaction。
//
// M5 限制：
//   - 谓词只支持 <col> <op> <literal> 或 <literal> <op> <col> 形式
//   - 谓词列必须是数值类型（INT32/INT64/FLOAT/DOUBLE）
//   - STRING 列的 compaction 在 CPU 上做（用 GPU 算出的 mask）
//
// 流程：
//   1. 从 child 拉取 batch
//   2. 解析谓词 → (col_idx, CompareOp, value)
//   3. 谓词列拷到 GPU，filter_mask_kernel 计算 mask
//   4. thrust::exclusive_scan 计算 scatter 索引
//   5. 所有列拷到 GPU，scatter_kernel 紧凑化（STRING 列在 CPU 紧凑化）
//   6. 结果拷回 host，返回 batch
class GpuFilterOperator : public Operator {
public:
    GpuFilterOperator(std::unique_ptr<Operator> child,
                      std::unique_ptr<Expr> predicate,
                      Schema output_schema);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

    // 暴露原始谓词 Expr，供 GpuAggOperator 的 Fused Filter+Agg 路径解析复用
    const std::unique_ptr<Expr>& predicate_expr() const { return predicate_; }
    // 暴露 child（通常为 GpuScanOperator），Fused 路径需直接从 Scan 拉取原始数据
    Operator* child() const { return child_.get(); }

private:
    std::unique_ptr<Operator> child_;
    std::unique_ptr<Expr> predicate_;
    Schema output_schema_;
};

}  // namespace lightningdb
