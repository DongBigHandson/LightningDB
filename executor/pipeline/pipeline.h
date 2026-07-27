#pragma once

#include <memory>
#include <string>
#include <vector>
#include "executor/operator/operator.h"
#include "sql/plan/logical_plan.h"
#include "storage/catalog/catalog.h"

namespace lightningdb {

// Pipeline：驱动一个 operator 链，收集结果。
// 一次 next() 返回一个 batch；execute() 收集所有 batch。
class Pipeline {
public:
    explicit Pipeline(std::unique_ptr<Operator> root);

    // 执行整个 pipeline，收集所有非空 batch
    std::vector<Batch> execute();

    // 流式执行：每次返回一个 batch（空 batch 表示结束）
    Batch next();

    // 重置整条 operator 链
    void reset();

private:
    std::unique_ptr<Operator> root_;
};

// Executor：从 LogicalPlan 构建执行树并驱动。
// M4 支持 Scan / Filter / Project；Join/Aggregate/Sort/Limit 报 "not supported in M4"。
class Executor {
public:
    explicit Executor(Catalog* catalog);

    // 执行逻辑计划，返回结果 batches
    std::vector<Batch> execute(const LogicalPlanNode& plan);

    // 解析并执行 SQL 字符串
    std::vector<Batch> execute_sql(const std::string& sql);

private:
    Catalog* catalog_;
    // 把逻辑计划节点递归翻译成物理算子树
    std::unique_ptr<Operator> build_operator(const LogicalPlanNode& plan);
};

}  // namespace lightningdb
