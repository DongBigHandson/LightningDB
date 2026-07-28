#pragma once

#include <memory>
#include <string>
#include <vector>
#include "executor/operator/operator.h"
#include "sql/optimizer/cost_model.h"
#include "sql/plan/logical_plan.h"
#include "storage/catalog/catalog.h"

#ifdef LIGHTNINGDB_USE_GPU
namespace lightningdb {
class GpuBufferPool;
}
#endif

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
//
// Task 4 (多查询并发)：新增 execute_concurrent / execute_sql_concurrent
// 接口，支持多个查询分配到不同 CUDA stream 并发执行。
class Executor {
public:
    explicit Executor(Catalog* catalog);

    // 执行逻辑计划，返回结果 batches
    std::vector<Batch> execute(const LogicalPlanNode& plan);

    // 解析并执行 SQL 字符串
    std::vector<Batch> execute_sql(const std::string& sql);

    // ===== Task 4: 多查询并发执行 =====
    // 并发执行多个逻辑计划，每个查询分配到不同的 CUDA stream 对。
    // plans: 查询计划列表（每个元素是一个独立的 LogicalPlanNode 根节点）
    // 返回每个查询的结果列表（与 plans 一一对应）
    // 注意：plans 中的 unique_ptr 会被 move 消费
    std::vector<std::vector<Batch>> execute_concurrent(
        std::vector<std::unique_ptr<LogicalPlanNode>>& plans);

    // 并发执行多个 SQL 字符串（便捷接口，内部解析后调 execute_concurrent）
    std::vector<std::vector<Batch>> execute_sql_concurrent(
        const std::vector<std::string>& sqls);

    // 配置最大并发数（默认 4）。
    // 实际并发数为 min(max_concurrency_, queries.size())。
    // 必须在 execute_concurrent 之前调用。
    void set_max_concurrency(size_t n) { max_concurrency_ = n; }
    size_t get_max_concurrency() const { return max_concurrency_; }

    // GUC: 强制使用 GPU（忽略 cost model 的 CPU 建议）
    // 注意：若编译时未启用 GPU（USE_GPU=OFF），force_gpu 不会生效，回退 CPU。
    void set_force_gpu(bool force) { force_gpu_ = force; }
    bool get_force_gpu() const { return force_gpu_; }

    // GUC: 强制使用 CPU（M10 新增，用于 benchmark 对比）
    // 优先级高于 force_gpu：force_cpu=true 时一律走 CPU 路径。
    void set_force_cpu(bool force) { force_cpu_ = force; }
    bool get_force_cpu() const { return force_cpu_; }

#ifdef LIGHTNINGDB_USE_GPU
    // Task 4 (gpu-data-residency): 启用 GPU 数据驻留模式
    // 启用后 build_operator 构造 GpuScanOperator 时传入 use_residency=true
    // 与指定 table_id，使 GpuAggOperator 命中 GpuBufferPool 时跳过 H2D
    void set_use_residency(bool flag) { use_residency_ = flag; }
    bool get_use_residency() const { return use_residency_; }
    void set_residency_table_id(uint32_t tid) { residency_table_id_ = tid; }
    uint32_t get_residency_table_id() const { return residency_table_id_; }
#endif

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
    size_t max_concurrency_ = 4;      // Task 4: 最大并发数（默认 4）
#ifdef LIGHTNINGDB_USE_GPU
    bool use_residency_ = false;              // Task 4: 是否启用 GPU 数据驻留
    uint32_t residency_table_id_ = 0;         // Task 4: 驻留列的 table_id
#endif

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
