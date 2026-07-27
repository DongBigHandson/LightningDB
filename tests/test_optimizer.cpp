// M9 简化查询优化器测试
//
// 测试覆盖（spec Task 24 要求的 5 个用例）：
//   1. SmallTableUsesCpu       — 1000 行表，cost model 建议 CPU，Executor 跑 CPU
//   2. LargeTableUsesGpu       — 1M 行表，cost model 建议 GPU，Executor 跑 GPU（若编译启用）
//   3. ForceGpu                — 小表 + force_gpu=true，强制 GPU 路径
//   4. JoinSmallTableAsBuild   — 大表 JOIN 小表，小表已在 build side，无需 swap
//   5. JoinAutoSwap            — 小表 JOIN 大表（顺序写反），优化器 swap 让小表回 build side
//
// 说明：
//   - 测试在 USE_GPU=ON 和 OFF 两种编译模式下都能跑。
//   - GPU 相关断言用 #ifdef LIGHTNINGDB_USE_GPU 保护，OFF 时回退 CPU 不断言 GPU。
//   - cost model 的决策（prefer_gpu / join_swapped）在两种模式下都可验证。

#include <gtest/gtest.h>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include "executor/pipeline/pipeline.h"
#include "sql/optimizer/cost_model.h"
#include "storage/catalog/catalog.h"
#include "storage/table/table.h"

namespace lightningdb {

// ===================== 辅助函数 =====================

// 统计所有 batch 的总行数
static size_t total_rows(const std::vector<Batch>& batches) {
    size_t n = 0;
    for (const auto& b : batches) n += b.num_rows;
    return n;
}

// 创建单列表 t(id INT64)，n 行
static std::unique_ptr<Table> make_simple_table(const std::string& name, size_t n) {
    Schema schema({{"id", TypeId::INT64}});
    auto table = std::make_unique<Table>(name, std::move(schema));
    for (size_t i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, static_cast<int64_t>(i));
    }
    return table;
}

// 创建带 key 的表 name(id INT64, key INT64)，n 行，key = i % mod
// 用于 JOIN 测试：mod 控制每个 key 重复多少次
static std::unique_ptr<Table> make_keyed_table(const std::string& name,
                                               size_t n, size_t mod) {
    Schema schema({{"id", TypeId::INT64}, {"key", TypeId::INT64}});
    auto table = std::make_unique<Table>(name, std::move(schema));
    for (size_t i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, static_cast<int64_t>(i));
        c->append_int64(1, static_cast<int64_t>(mod > 0 ? i % mod : 0));
    }
    return table;
}

// ===================== CostModel 单元测试 =====================

// 直接测 CostModel：小表估算行数 < 阈值，建议 CPU
TEST(Optimizer, CostModelSmallTable) {
    Catalog catalog;
    catalog.add_table(make_simple_table("t", 1000));

    CostModel model(&catalog);
    // 手工构造 LogicalPlan: SELECT id FROM t
    auto plan = std::make_unique<LogicalPlanNode>(LogicalOpType::PROJECT);
    auto scan = std::make_unique<LogicalPlanNode>(LogicalOpType::SCAN);
    scan->table_name = "t";
    auto col = std::make_unique<Expr>(Expr::COLUMN_REF);
    col->name = "id";
    plan->projections.push_back(std::move(col));
    plan->children.push_back(std::move(scan));

    CostEstimate est = model.estimate(*plan);
    EXPECT_EQ(est.estimated_rows, 1000u);
    EXPECT_FALSE(est.prefer_gpu);  // 1000 < 100000
}

// 直接测 CostModel：大表估算行数 >= 阈值，建议 GPU
TEST(Optimizer, CostModelLargeTable) {
    Catalog catalog;
    catalog.add_table(make_simple_table("t", 200'000));

    CostModel model(&catalog);
    auto scan = std::make_unique<LogicalPlanNode>(LogicalOpType::SCAN);
    scan->table_name = "t";

    CostEstimate est = model.estimate(*scan);
    EXPECT_EQ(est.estimated_rows, 200'000u);
    EXPECT_TRUE(est.prefer_gpu);  // 200000 >= 100000
}

// 直接测 CostModel：FILTER 估算 = input * 10%
TEST(Optimizer, CostModelFilterSelectivity) {
    Catalog catalog;
    catalog.add_table(make_simple_table("t", 100'000));

    CostModel model(&catalog);
    // SELECT id FROM t WHERE id > 0 → Filter(Scan(t))
    auto filter = std::make_unique<LogicalPlanNode>(LogicalOpType::FILTER);
    auto scan = std::make_unique<LogicalPlanNode>(LogicalOpType::SCAN);
    scan->table_name = "t";
    auto pred = std::make_unique<Expr>(Expr::BINARY_OP);
    pred->str_val = ">";
    auto lhs = std::make_unique<Expr>(Expr::COLUMN_REF);
    lhs->name = "id";
    auto rhs = std::make_unique<Expr>(Expr::LITERAL_INT);
    rhs->int_val = 0;
    pred->children.push_back(std::move(lhs));
    pred->children.push_back(std::move(rhs));
    filter->predicate = std::move(pred);
    filter->children.push_back(std::move(scan));

    CostEstimate est = model.estimate(*filter);
    // 100000 * 10% = 10000 < 100000 → CPU
    EXPECT_EQ(est.estimated_rows, 10'000u);
    EXPECT_FALSE(est.prefer_gpu);
}

// ===================== Executor 集成测试（spec 要求的 5 个用例）=====================

// 测试 1：小表（1000 行）→ cost model 建议 CPU，Executor 实际跑 CPU
TEST(Optimizer, SmallTableUsesCpu) {
    Catalog catalog;
    catalog.add_table(make_simple_table("t", 1000));

    Executor executor(&catalog);
    auto batches = executor.execute_sql("SELECT id FROM t");

    EXPECT_EQ(total_rows(batches), 1000u);
    // cost model 建议走 CPU
    EXPECT_FALSE(executor.last_cost_estimate().prefer_gpu);
    // 实际也走 CPU（无论是否编译 GPU，小表都不走 GPU）
    EXPECT_FALSE(executor.last_used_gpu());
}

// 测试 2：大表（1M 行）→ cost model 建议 GPU
// 编译启用 GPU 时 Executor 跑 GPU；否则回退 CPU
TEST(Optimizer, LargeTableUsesGpu) {
    Catalog catalog;
    catalog.add_table(make_simple_table("t", 1'000'000));

    Executor executor(&catalog);
    auto batches = executor.execute_sql("SELECT id FROM t");

    EXPECT_EQ(total_rows(batches), 1'000'000u);
    // cost model 建议走 GPU（1M >= 10万阈值）
    EXPECT_TRUE(executor.last_cost_estimate().prefer_gpu);
#ifdef LIGHTNINGDB_USE_GPU
    // 编译启用了 GPU，实际走 GPU
    EXPECT_TRUE(executor.last_used_gpu());
    std::cout << "LargeTableUsesGpu: GPU path selected" << std::endl;
#else
    // 未编译 GPU，回退 CPU
    EXPECT_FALSE(executor.last_used_gpu());
    std::cout << "LargeTableUsesGpu: GPU not compiled, fell back to CPU" << std::endl;
#endif
}

// 测试 3：小表 + force_gpu=true → 强制 GPU 路径
TEST(Optimizer, ForceGpu) {
    Catalog catalog;
    catalog.add_table(make_simple_table("t", 1000));

    Executor executor(&catalog);
    executor.set_force_gpu(true);
    EXPECT_TRUE(executor.get_force_gpu());

    auto batches = executor.execute_sql("SELECT id FROM t");

    EXPECT_EQ(total_rows(batches), 1000u);
    // cost model 仍建议 CPU（数据量小），但 force_gpu 覆盖决策
    EXPECT_FALSE(executor.last_cost_estimate().prefer_gpu);
#ifdef LIGHTNINGDB_USE_GPU
    // 编译启用了 GPU → force_gpu 生效，走 GPU
    EXPECT_TRUE(executor.last_used_gpu());
    std::cout << "ForceGpu: GPU path forced" << std::endl;
#else
    // 未编译 GPU → force_gpu 无法生效，回退 CPU（不抛异常）
    EXPECT_FALSE(executor.last_used_gpu());
    std::cout << "ForceGpu: GPU not compiled, fell back to CPU" << std::endl;
#endif
}

// 测试 4：大表 JOIN 小表（顺序正确）→ 小表已在 build side，无需 swap
TEST(Optimizer, JoinSmallTableAsBuild) {
    Catalog catalog;
    // big: 10万行（达到 GPU 阈值），key = i % 1000
    catalog.add_table(make_keyed_table("big", 100'000, 1000));
    // small: 1000 行，key = 0..999
    catalog.add_table(make_keyed_table("small", 1000, 1000));

    Executor executor(&catalog);
    auto batches = executor.execute_sql(
        "SELECT * FROM big JOIN small ON big.key = small.key");

    // 每个 big 行匹配 1 个 small 行 → 10万输出
    EXPECT_EQ(total_rows(batches), 100'000u);
    // big 已在左（probe），small 已在右（build），无需 swap
    EXPECT_FALSE(executor.last_cost_estimate().join_swapped);
}

// 测试 5：小表 JOIN 大表（顺序写反）→ 优化器 swap 让小表回 build side
TEST(Optimizer, JoinAutoSwap) {
    Catalog catalog;
    catalog.add_table(make_keyed_table("small", 1000, 1000));
    catalog.add_table(make_keyed_table("big", 100'000, 1000));

    Executor executor(&catalog);
    auto batches = executor.execute_sql(
        "SELECT * FROM small JOIN big ON small.key = big.key");

    // INNER JOIN 交换律：结果行数与 big JOIN small 相同 = 10万
    EXPECT_EQ(total_rows(batches), 100'000u);
    // 小表在左，被 swap 到 build side（right）
    EXPECT_TRUE(executor.last_cost_estimate().join_swapped);
}

// 测试 6：force_gpu=false 默认值 + 多次执行 last_estimate_ 更新
TEST(Optimizer, DefaultNoForceGpu) {
    Catalog catalog;
    catalog.add_table(make_simple_table("t", 500));

    Executor executor(&catalog);
    // 默认 force_gpu=false
    EXPECT_FALSE(executor.get_force_gpu());

    auto batches = executor.execute_sql("SELECT id FROM t");
    EXPECT_EQ(total_rows(batches), 500u);
    EXPECT_FALSE(executor.last_cost_estimate().prefer_gpu);
    EXPECT_FALSE(executor.last_used_gpu());
}

}  // namespace lightningdb
