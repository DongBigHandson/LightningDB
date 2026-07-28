// Task 1: Perfect Hash Aggregation 单元测试
//
// 测试覆盖：
//   1. PerfectPathCorrectness — 100K 行 customer_id∈[0,9999]，Perfect 路径 SUM/COUNT/MIN/MAX
//      结果与 CPU 基准（ground truth）完全一致
//   2. PerfectPathWithAvg     — Perfect 路径包含 AVG 的正确性
//   3. BaselineFallback       — 值域 > 2^20 时回退 Baseline，结果仍正确（回归测试）
//
// 说明：GPU 输出顺序非确定，所有 GROUP BY 测试用 map<key, values> 做无序比较。
// Perfect 路径与 Baseline 路径均与 CPU 基准对比，若两者都匹配 CPU 则彼此一致。

#include <gtest/gtest.h>
#include <chrono>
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

// 统计所有 batch 的总行数
static size_t total_rows(const std::vector<Batch>& batches) {
    size_t n = 0;
    for (const auto& b : batches) n += b.num_rows;
    return n;
}

// LCG 随机数（与 comparison_bench.cpp 一致的算法，保证可复现）
static uint64_t lcg_state = 12345;
static uint64_t lcg_rand(uint64_t range) {
    if (range == 0) return 0;
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (lcg_state >> 32) % range;
}

// 创建 orders 表：customer_id INT64, amount INT64
// customer_id ∈ [0, num_customers-1]，amount ∈ [100, 10099]
static std::unique_ptr<Table> make_orders_table(int num_rows, int num_customers) {
    Schema schema({{"customer_id", TypeId::INT64}, {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    lcg_state = 12345;  // 固定种子，保证可复现
    for (int i = 0; i < num_rows; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, static_cast<int64_t>(lcg_rand(num_customers)));
        chunk->append_int64(1, 100 + static_cast<int64_t>(lcg_rand(9900)));
    }
    return table;
}

// 聚合结果：customer_id -> (sum, count, min, max)
struct AggResult {
    int64_t sum;
    int64_t count;
    int64_t min;
    int64_t max;
};

// 从 batch 结果收集到 map
static std::map<int64_t, AggResult> collect_results(
    const std::vector<Batch>& batches) {
    std::map<int64_t, AggResult> results;
    for (const auto& b : batches) {
        auto* id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* sum_col = static_cast<Int64Column*>(b.columns[1]);
        auto* count_col = static_cast<Int64Column*>(b.columns[2]);
        auto* min_col = static_cast<Int64Column*>(b.columns[3]);
        auto* max_col = static_cast<Int64Column*>(b.columns[4]);
        for (size_t i = 0; i < b.num_rows; i++) {
            results[id_col->get(i)] = {
                sum_col->get(i),
                count_col->get(i),
                min_col->get(i),
                max_col->get(i)
            };
        }
    }
    return results;
}

// ===================== 测试用例 =====================

// 测试 1：Perfect 路径正确性（100K 行，customer_id∈[0,9999]，值域 10000 ≤ 2^20）
// SELECT customer_id, SUM(amount), COUNT(*), MIN(amount), MAX(amount) FROM orders GROUP BY customer_id
TEST(GpuPerfectAgg, PerfectPathCorrectness) {
    const int N = 100'000;
    const int NUM_CUSTOMERS = 10'000;  // 值域 10000，触发 Perfect 路径
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount), COUNT(*), MIN(amount), MAX(amount) "
        "FROM orders GROUP BY customer_id";

    // CPU 基准（ground truth）
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    auto cpu_results = collect_results(cpu_batches);
    std::cout << "CPU groups: " << cpu_results.size() << std::endl;

    // GPU Perfect 路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_results = collect_results(gpu_batches);
    std::cout << "GPU groups: " << gpu_results.size() << std::endl;

    // group 数一致
    EXPECT_EQ(gpu_results.size(), cpu_results.size());

    // 每个 group 的聚合值完全一致
    for (const auto& [cid, cpu_val] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second.sum,   cpu_val.sum)   << "SUM 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.count, cpu_val.count) << "COUNT 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.min,   cpu_val.min)   << "MIN 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.max,   cpu_val.max)   << "MAX 不一致 customer_id=" << cid;
    }
}

// 测试 2：Perfect 路径包含 AVG 的正确性
TEST(GpuPerfectAgg, PerfectPathWithAvg) {
    const int N = 50'000;
    const int NUM_CUSTOMERS = 5'000;  // 值域 5000，触发 Perfect 路径
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount), COUNT(*), AVG(amount) "
        "FROM orders GROUP BY customer_id";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);

    // 收集 CPU 结果：cid -> (sum, count, avg)
    std::map<int64_t, std::tuple<int64_t, int64_t, double>> cpu_results;
    for (const auto& b : cpu_batches) {
        auto* id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* sum_col = static_cast<Int64Column*>(b.columns[1]);
        auto* count_col = static_cast<Int64Column*>(b.columns[2]);
        auto* avg_col = static_cast<DoubleColumn*>(b.columns[3]);
        for (size_t i = 0; i < b.num_rows; i++) {
            cpu_results[id_col->get(i)] = {
                sum_col->get(i), count_col->get(i), avg_col->get(i)
            };
        }
    }

    // GPU Perfect 路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);

    std::map<int64_t, std::tuple<int64_t, int64_t, double>> gpu_results;
    for (const auto& b : gpu_batches) {
        auto* id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* sum_col = static_cast<Int64Column*>(b.columns[1]);
        auto* count_col = static_cast<Int64Column*>(b.columns[2]);
        auto* avg_col = static_cast<DoubleColumn*>(b.columns[3]);
        for (size_t i = 0; i < b.num_rows; i++) {
            gpu_results[id_col->get(i)] = {
                sum_col->get(i), count_col->get(i), avg_col->get(i)
            };
        }
    }

    EXPECT_EQ(gpu_results.size(), cpu_results.size());
    for (const auto& [cid, cpu_val] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(std::get<0>(it->second), std::get<0>(cpu_val)) << "SUM 不一致 cid=" << cid;
        EXPECT_EQ(std::get<1>(it->second), std::get<1>(cpu_val)) << "COUNT 不一致 cid=" << cid;
        EXPECT_DOUBLE_EQ(std::get<2>(it->second), std::get<2>(cpu_val)) << "AVG 不一致 cid=" << cid;
    }
}

// 测试 3：值域 > 2^20 时回退 Baseline，结果仍正确（回归测试）
// 用稀疏 key：500 个不同值分布在 [0, 1097800]，值域 1097801 > 2^20=1048576
// 强制走 Baseline 回退，同时 group 数（≤500）不超出 Baseline hash table 容量
TEST(GpuPerfectAgg, BaselineFallback) {
    const int N = 100'000;
    const int NUM_GROUPS = 500;
    const int64_t KEY_STRIDE = 2200;  // 500*2200-1 = 1097800 > 2^20
    // 生成稀疏 customer_id：cid = lcg_rand(500) * 2200
    Schema schema({{"customer_id", TypeId::INT64}, {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    lcg_state = 98765;  // 不同种子，避免与前两个测试数据雷同
    for (int i = 0; i < N; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, static_cast<int64_t>(lcg_rand(NUM_GROUPS)) * KEY_STRIDE);
        chunk->append_int64(1, 100 + static_cast<int64_t>(lcg_rand(9900)));
    }
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount), COUNT(*), MIN(amount), MAX(amount) "
        "FROM orders GROUP BY customer_id";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    auto cpu_results = collect_results(cpu_batches);
    std::cout << "Baseline test CPU groups: " << cpu_results.size() << std::endl;

    // GPU Baseline 路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_results = collect_results(gpu_batches);
    std::cout << "Baseline test GPU groups: " << gpu_results.size() << std::endl;

    EXPECT_EQ(gpu_results.size(), cpu_results.size());
    for (const auto& [cid, cpu_val] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second.sum,   cpu_val.sum)   << "SUM 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.count, cpu_val.count) << "COUNT 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.min,   cpu_val.min)   << "MIN 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.max,   cpu_val.max)   << "MAX 不一致 customer_id=" << cid;
    }
}

}  // namespace lightningdb
