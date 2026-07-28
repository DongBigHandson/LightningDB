// Task 2: Fused Filter+Agg 单元测试
//
// 测试覆盖：
//   1. FusedPathCorrectness — 100K 行 Q3 等价查询（amount > 5000），
//      Fused 路径结果与 CPU 基准完全一致
//   2. FusedPathEqOp        — 不同比较运算符（EQ/NE/LT/LE/GT/GE）正确性
//   3. FusedPathMultipleAggs — Fused 路径包含 SUM/COUNT/MIN/MAX 多聚合
//   4. FusedPathNoMatch      — 谓词无行通过时返回空结果
//
// 说明：GPU 输出顺序非确定，所有 GROUP BY 测试用 map<key, values> 做无序比较。
// Fused 路径在 GpuAggOperator 中自动触发（child 为 GpuFilterOperator 时）。

#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "executor/expr/expr.h"
#include "executor/pipeline/pipeline.h"
#include "storage/catalog/catalog.h"
#include "storage/column/column.h"
#include "storage/table/table.h"

namespace lightningdb {

// ===================== 辅助函数 =====================

// LCG 随机数（与 comparison_bench.cpp / test_gpu_perfect_agg.cpp 一致）
static uint64_t lcg_state = 12345;
static uint64_t lcg_rand(uint64_t range) {
    if (range == 0) return 0;
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (lcg_state >> 32) % range;
}

// 创建 orders 表：customer_id INT64, amount INT64
// customer_id ∈ [0, num_customers-1]，amount ∈ [100, 100+amount_range)
static std::unique_ptr<Table> make_orders_table(int num_rows, int num_customers,
                                                  int amount_base = 100,
                                                  int amount_range = 9900) {
    Schema schema({{"customer_id", TypeId::INT64}, {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    lcg_state = 12345;  // 固定种子，保证可复现
    for (int i = 0; i < num_rows; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, static_cast<int64_t>(lcg_rand(num_customers)));
        chunk->append_int64(1, amount_base + static_cast<int64_t>(lcg_rand(amount_range)));
    }
    return table;
}

// 聚合结果：customer_id -> sum
struct SumResult {
    int64_t sum;
};

// 从 batch 结果收集到 map（Q3 格式：customer_id, SUM(amount)）
static std::map<int64_t, int64_t> collect_sum_results(
    const std::vector<Batch>& batches) {
    std::map<int64_t, int64_t> results;
    for (const auto& b : batches) {
        auto* id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* sum_col = static_cast<Int64Column*>(b.columns[1]);
        for (size_t i = 0; i < b.num_rows; i++) {
            results[id_col->get(i)] = sum_col->get(i);
        }
    }
    return results;
}

// 多聚合结果：customer_id -> (sum, count, min, max)
struct MultiAggResult {
    int64_t sum;
    int64_t count;
    int64_t min;
    int64_t max;
};

static std::map<int64_t, MultiAggResult> collect_multi_results(
    const std::vector<Batch>& batches) {
    std::map<int64_t, MultiAggResult> results;
    for (const auto& b : batches) {
        auto* id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* sum_col = static_cast<Int64Column*>(b.columns[1]);
        auto* count_col = static_cast<Int64Column*>(b.columns[2]);
        auto* min_col = static_cast<Int64Column*>(b.columns[3]);
        auto* max_col = static_cast<Int64Column*>(b.columns[4]);
        for (size_t i = 0; i < b.num_rows; i++) {
            results[id_col->get(i)] = {
                sum_col->get(i), count_col->get(i),
                min_col->get(i), max_col->get(i)
            };
        }
    }
    return results;
}

// ===================== 测试用例 =====================

// 测试 1：Fused 路径正确性（Q3 等价查询：amount > 5000）
// SELECT customer_id, SUM(amount) FROM orders WHERE amount > 5000 GROUP BY customer_id
TEST(GpuFusedFilterAgg, FusedPathCorrectness) {
    const int N = 100'000;
    const int NUM_CUSTOMERS = 10'000;  // 值域 10000 ≤ 2^20，触发 Perfect 路径
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount) FROM orders "
        "WHERE amount > 5000 GROUP BY customer_id";

    // CPU 基准（ground truth）
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    auto cpu_results = collect_sum_results(cpu_batches);
    std::cout << "CPU Q3 groups: " << cpu_results.size() << std::endl;

    // GPU Fused 路径（child 为 GpuFilterOperator 时自动触发）
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_results = collect_sum_results(gpu_batches);
    std::cout << "GPU Q3 groups: " << gpu_results.size() << std::endl;

    // group 数一致
    EXPECT_EQ(gpu_results.size(), cpu_results.size());

    // 每个 group 的 SUM 完全一致
    for (const auto& [cid, cpu_sum] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second, cpu_sum) << "SUM 不一致 customer_id=" << cid;
    }
}

// 测试 2：不同比较运算符正确性
// 对每种 CompareOp 都验证 Fused 路径与 CPU 一致
TEST(GpuFusedFilterAgg, FusedPathEqOp) {
    const int N = 50'000;
    const int NUM_CUSTOMERS = 5'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS, 100, 1000);  // amount ∈ [100, 1099]
    Catalog catalog;
    catalog.add_table(std::move(table));

    // 测试所有 6 种比较运算符，阈值取中间值 600
    struct TestCase {
        const char* op;
        int threshold;
    };
    std::vector<TestCase> cases = {
        {"=", 600}, {"!=", 600}, {"<", 600}, {">", 600},
        {"<=", 600}, {">=", 600}
    };

    for (const auto& tc : cases) {
        std::string sql = "SELECT customer_id, SUM(amount) FROM orders WHERE amount " +
                          std::string(tc.op) + " " + std::to_string(tc.threshold) +
                          " GROUP BY customer_id";

        Executor cpu_exec(&catalog);
        cpu_exec.set_force_cpu(true);
        auto cpu_results = collect_sum_results(cpu_exec.execute_sql(sql));

        Executor gpu_exec(&catalog);
        gpu_exec.set_force_gpu(true);
        auto gpu_results = collect_sum_results(gpu_exec.execute_sql(sql));

        EXPECT_EQ(gpu_results.size(), cpu_results.size())
            << "group 数不一致 op=" << tc.op;
        for (const auto& [cid, cpu_sum] : cpu_results) {
            auto it = gpu_results.find(cid);
            ASSERT_NE(it, gpu_results.end())
                << "GPU 缺少 customer_id=" << cid << " op=" << tc.op;
            EXPECT_EQ(it->second, cpu_sum)
                << "SUM 不一致 cid=" << cid << " op=" << tc.op;
        }
    }
}

// 测试 3：Fused 路径多聚合（SUM/COUNT/MIN/MAX）
TEST(GpuFusedFilterAgg, FusedPathMultipleAggs) {
    const int N = 100'000;
    const int NUM_CUSTOMERS = 10'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount), COUNT(*), MIN(amount), MAX(amount) "
        "FROM orders WHERE amount > 5000 GROUP BY customer_id";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_results = collect_multi_results(cpu_exec.execute_sql(sql));
    std::cout << "CPU multi-agg groups: " << cpu_results.size() << std::endl;

    // GPU Fused 路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_results = collect_multi_results(gpu_exec.execute_sql(sql));
    std::cout << "GPU multi-agg groups: " << gpu_results.size() << std::endl;

    EXPECT_EQ(gpu_results.size(), cpu_results.size());
    for (const auto& [cid, cpu_val] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second.sum,   cpu_val.sum)   << "SUM 不一致 cid=" << cid;
        EXPECT_EQ(it->second.count, cpu_val.count) << "COUNT 不一致 cid=" << cid;
        EXPECT_EQ(it->second.min,   cpu_val.min)   << "MIN 不一致 cid=" << cid;
        EXPECT_EQ(it->second.max,   cpu_val.max)   << "MAX 不一致 cid=" << cid;
    }
}

// 测试 4：谓词无行通过时返回空结果
TEST(GpuFusedFilterAgg, FusedPathNoMatch) {
    const int N = 10'000;
    const int NUM_CUSTOMERS = 1'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS, 100, 1000);  // amount ∈ [100, 1099]
    Catalog catalog;
    catalog.add_table(std::move(table));

    // amount > 999999 不可能有行通过
    const std::string sql =
        "SELECT customer_id, SUM(amount) FROM orders "
        "WHERE amount > 999999 GROUP BY customer_id";

    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);

    // 应返回 0 行
    size_t total_rows = 0;
    for (const auto& b : gpu_batches) total_rows += b.num_rows;
    EXPECT_EQ(total_rows, 0u);
}

}  // namespace lightningdb
