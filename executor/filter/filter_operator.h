#pragma once

#include <memory>
#include "executor/operator/operator.h"
#include "sql/plan/logical_plan.h"

namespace lightningdb {

// Filter 算子：拉取 child 的 batch，按 predicate 过滤行，返回紧凑后的 batch。
// 输出 schema 与 child 相同（filter 不改变列结构）。
class FilterOperator : public Operator {
public:
    FilterOperator(std::unique_ptr<Operator> child,
                   std::unique_ptr<Expr> predicate,
                   Schema output_schema);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

private:
    std::unique_ptr<Operator> child_;
    std::unique_ptr<Expr> predicate_;
    Schema output_schema_;
};

}  // namespace lightningdb
