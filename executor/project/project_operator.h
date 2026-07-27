#pragma once

#include <memory>
#include <vector>
#include "executor/operator/operator.h"
#include "sql/plan/logical_plan.h"

namespace lightningdb {

// Project 算子：拉取 child 的 batch，按 projections 选择列或计算表达式。
// 每个 projection 求值成一个新列，放进 batch.owned。
// M4 不支持 SELECT *（parser 不生成 PROJECT 节点）；不支持聚合函数。
class ProjectOperator : public Operator {
public:
    ProjectOperator(std::unique_ptr<Operator> child,
                    std::vector<std::unique_ptr<Expr>> projections,
                    Schema output_schema);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

private:
    std::unique_ptr<Operator> child_;
    std::vector<std::unique_ptr<Expr>> projections_;
    Schema output_schema_;
};

}  // namespace lightningdb
