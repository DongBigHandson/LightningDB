#pragma once

#include <memory>
#include <string>
#include <vector>
#include "executor/operator/operator.h"
#include "sql/optimizer/cost_model.h"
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
// M4 支持 Scan / Filter / Project；M6 加 Hash Join；M8 加 Aggregation。
// M9：集成 cost model，根据数据量运行期选择 CPU/GPU 路径，
//     并在 JOIN 时把小表自动放到 build side（right child）。
class Executor {
public:
    explicit Executor(Catalog* catalog);

    // 执行逻辑计划，返回结果 batches
    std::vector<Batch> execute(const LogicalPlanNode& plan);

    // 解析并执行 SQL 字符串
    std::vector<Batch> execute_sql(const std::string& sql);

    // GUC: 强制使用 GPU（忽略 cost model 的 CPU 建议）
    // 注意：若编译时未启用 GPU（USE_GPU=OFF），force_gpu 不会生效，回退 CPU。
    void set_force_gpu(bool force) { force_gpu_ = force; }
    bool get_force_gpu() const { return force_gpu_; }

    // GUC: 强制使用 CPU（M10 新增，用于 benchmark 对比）
    // 优先级高于 force_gpu：force_cpu=true 时一律走 CPU 路径。
    void set_force_cpu(bool force) { force_cpu_ = force; }
    bool get_force_cpu() const { return force_cpu_; }

    // 上次执行的成本估算结果（含 prefer_gpu / join_swapped / reason）
    const CostEstimate& last_cost_estimate() const { return last_estimate_; }
    // 上次执行是否实际使用了 GPU 算子
    bool last_used_gpu() const { return last_used_gpu_; }

private:
    Catalog* catalog_;
    CostModel cost_model_;
    bool force_gpu_ = false;          // GUC: force_gpu
    bool force_cpu_ = false;          // GUC: force_cpu（M10 新增，benchmark 用）
    CostEstimate last_estimate_;      // 上次执行的 cost 估算结果
    bool last_used_gpu_ = false;      // 上次执行是否实际用了 GPU

    // 带优化器逻辑（cost model 决策 + join swap）的入口：
    // 估算 plan → 决定 use_gpu → 调 build_operator 构建算子树
    std::unique_ptr<Operator> build_operator_with_optimization(
        const LogicalPlanNode& plan);

    // 按指定后端（CPU/GPU）递归构建算子树。
    // JOIN 节点会检查左右子树行数，必要时 swap 让小表作为 build side。
    // use_gpu=true 时优先选 GPU 算子（需编译期启用 GPU，否则回退 CPU）。
    std::unique_ptr<Operator> build_operator(const LogicalPlanNode& plan,
                                             bool use_gpu);
};

}  // namespace lightningdb
