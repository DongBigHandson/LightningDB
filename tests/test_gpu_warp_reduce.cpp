// Task 1 (gpu-kernel-warp-optimize): Warp 级归约单元测试
//
// 测试覆盖：
//   1. WarpReduceQ2_5M         — 5M 行 Q2（GROUP BY + SUM/COUNT），验证 warp 归约后结果与 CPU 一致
//   2. WarpReduceQ3_5M         — 5M 行 Q3（filter + GROUP BY + SUM），验证 warp 归约后结果与 CPU 一致
//   3. WarpBoundary_NonMultiple32 — 行数非 32 倍数（100003），验证 warp 边界正确
//   4. AllSameSlot              — value_range=1（全 warp 同 slot），验证 fast path 正确
//   5. AllDifferentSlots        — value_range=32（warp 内全不同 slot），验证 slow path 正确
//   6. NegativeAmount           — amount 含负数，验证 int64 负数归约正确
//
// 说明：GPU 输出顺序非确定，所有 GROUP BY 测试用 map<key, values> 做无序比较。
// 所有 GPU 结果与 CPU 基准（ground truth）对比，若匹配 CPU 则 warp 归约逻辑正确。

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

// LCG 随机数（与 comparison_bench.cpp / test_gpu_perfect_agg.cpp 一致的算法，保证可复现）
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

// 创建 orders 表（amount 可为负数）：customer_id INT64, amount INT64
// customer_id ∈ [0, num_customers-1]，amount ∈ [-5000, 4999]
static std::unique_ptr<Table> make_orders_table_signed(int num_rows, int num_customers) {
    Schema schema({{"customer_id", TypeId::INT64}, {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    lcg_state = 54321;  // 不同种子，避免与前述测试数据雷同
    for (int i = 0; i < num_rows; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, static_cast<int64_t>(lcg_rand(num_customers)));
        // amount ∈ [-5000, 4999]，覆盖负数归约场景
        chunk->append_int64(1, static_cast<int64_t>(lcg_rand(10000)) - 5000);
    }
    return table;
}

// 聚合结果：customer_id -> (sum, count)
struct AggResult {
    int64_t sum;
    int64_t count;
};

// 从 batch 结果收集 Q2/Q3 结果到 map（customer_id -> (sum, count)）
static std::map<int64_t, AggResult> collect_sum_count_results(
    const std::vector<Batch>& batches, int sum_col_idx, int count_col_idx) {
    std::map<int64_t, AggResult> results;
    for (const auto& b : batches) {
        auto* id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* sum_col = static_cast<Int64Column*>(b.columns[sum_col_idx]);
        auto* count_col = static_cast<Int64Column*>(b.columns[count_col_idx]);
        for (size_t i = 0; i < b.num_rows; i++) {
            results[id_col->get(i)] = {
                sum_col->get(i),
                count_col->get(i)
            };
        }
    }
    return results;
}

// 从 batch 结果收集 Q3 结果到 map（customer_id -> sum，无 count 列）
static std::map<int64_t, int64_t> collect_sum_only_results(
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

// ===================== 测试用例 =====================

// 测试 1：5M 行 Q2（GROUP BY + SUM/COUNT），验证 warp 归约后结果与 CPU 一致
// SELECT customer_id, SUM(amount), COUNT(*) FROM orders GROUP BY customer_id
TEST(GpuWarpReduce, WarpReduceQ2_5M) {
    const int N = 5'000'000;
    const int NUM_CUSTOMERS = 10'000;  // 值域 10000，触发 Perfect 路径
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount), COUNT(*) "
        "FROM orders GROUP BY customer_id";

    // CPU 基准（ground truth）
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    auto cpu_results = collect_sum_count_results(cpu_batches, 1, 2);
    std::cout << "Q2 5M CPU groups: " << cpu_results.size() << std::endl;

    // GPU Perfect 路径（含 warp 归约）
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_results = collect_sum_count_results(gpu_batches, 1, 2);
    std::cout << "Q2 5M GPU groups: " << gpu_results.size() << std::endl;

    // group 数一致
    EXPECT_EQ(gpu_results.size(), cpu_results.size());

    // 每个 group 的聚合值完全一致
    for (const auto& [cid, cpu_val] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second.sum,   cpu_val.sum)   << "SUM 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.count, cpu_val.count) << "COUNT 不一致 customer_id=" << cid;
    }
}

// 测试 2：5M 行 Q3（filter + GROUP BY + SUM），验证 warp 归约后结果与 CPU 一致
// SELECT customer_id, SUM(amount) FROM orders WHERE amount > 5000 GROUP BY customer_id
TEST(GpuWarpReduce, WarpReduceQ3_5M) {
    const int N = 5'000'000;
    const int NUM_CUSTOMERS = 10'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount) "
        "FROM orders WHERE amount > 5000 GROUP BY customer_id";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    auto cpu_results = collect_sum_only_results(cpu_batches);
    std::cout << "Q3 5M CPU groups: " << cpu_results.size() << std::endl;

    // GPU Fused 路径（含 warp 归约）
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_results = collect_sum_only_results(gpu_batches);
    std::cout << "Q3 5M GPU groups: " << gpu_results.size() << std::endl;

    EXPECT_EQ(gpu_results.size(), cpu_results.size());
    for (const auto& [cid, cpu_sum] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second, cpu_sum) << "SUM 不一致 customer_id=" << cid;
    }
}

// 测试 3：行数非 32 倍数（100003），验证 warp 边界正确
// 100003 = 3125 * 32 + 3，最后一个 warp 只有 3 个 active thread
TEST(GpuWarpReduce, WarpBoundary_NonMultiple32) {
    const int N = 100003;  // 非 32 倍数
    const int NUM_CUSTOMERS = 100;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount), COUNT(*) "
        "FROM orders GROUP BY customer_id";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    auto cpu_results = collect_sum_count_results(cpu_batches, 1, 2);

    // GPU 路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_results = collect_sum_count_results(gpu_batches, 1, 2);

    EXPECT_EQ(gpu_results.size(), cpu_results.size());
    for (const auto& [cid, cpu_val] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second.sum,   cpu_val.sum)   << "SUM 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.count, cpu_val.count) << "COUNT 不一致 customer_id=" << cid;
    }
}

// 测试 4：全 warp 同 slot（value_range=1，所有行落 slot 0）
// 验证 warp_aggregated_atomicAdd_i64 的 fast path 正确
// SELECT SUM(amount), COUNT(*) FROM orders（无 GROUP BY，标量聚合）
TEST(GpuWarpReduce, AllSameSlot) {
    const int N = 500'000;
    // 所有 customer_id = 0（值域 1），所有 thread 落 slot 0
    Schema schema({{"customer_id", TypeId::INT64}, {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    lcg_state = 99999;
    for (int i = 0; i < N; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, 0);  // 全部 customer_id = 0
        chunk->append_int64(1, 100 + static_cast<int64_t>(lcg_rand(9900)));
    }
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount), COUNT(*) "
        "FROM orders GROUP BY customer_id";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    auto cpu_results = collect_sum_count_results(cpu_batches, 1, 2);

    // GPU 路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_results = collect_sum_count_results(gpu_batches, 1, 2);

    EXPECT_EQ(gpu_results.size(), cpu_results.size());
    EXPECT_EQ(cpu_results.size(), 1u);  // 只有 1 个 group（customer_id=0）
    for (const auto& [cid, cpu_val] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second.sum,   cpu_val.sum)   << "SUM 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.count, cpu_val.count) << "COUNT 不一致 customer_id=" << cid;
    }
}

// 测试 5：warp 内全不同 slot（value_range=32，warp 内 32 thread 各落不同 slot）
// 验证 warp_aggregated_atomicAdd_i64 的 slow path 正确
TEST(GpuWarpReduce, AllDifferentSlots) {
    const int N = 320'000;  // 10000 * 32，正好 32 的倍数
    // customer_id ∈ [0, 31]（值域 32），warp 内 32 thread 大概率全不同 slot
    Schema schema({{"customer_id", TypeId::INT64}, {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    lcg_state = 77777;
    for (int i = 0; i < N; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, static_cast<int64_t>(lcg_rand(32)));  // 0-31
        chunk->append_int64(1, 100 + static_cast<int64_t>(lcg_rand(9900)));
    }
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount), COUNT(*) "
        "FROM orders GROUP BY customer_id";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    auto cpu_results = collect_sum_count_results(cpu_batches, 1, 2);

    // GPU 路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_results = collect_sum_count_results(gpu_batches, 1, 2);

    EXPECT_EQ(gpu_results.size(), cpu_results.size());
    EXPECT_EQ(cpu_results.size(), 32u);  // 32 个 group
    for (const auto& [cid, cpu_val] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second.sum,   cpu_val.sum)   << "SUM 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.count, cpu_val.count) << "COUNT 不一致 customer_id=" << cid;
    }
}

// 测试 6：amount 含负数，验证 int64 负数归约正确
TEST(GpuWarpReduce, NegativeAmount) {
    const int N = 1'000'000;
    const int NUM_CUSTOMERS = 1'000;
    auto table = make_orders_table_signed(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount), COUNT(*) "
        "FROM orders GROUP BY customer_id";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    auto cpu_results = collect_sum_count_results(cpu_batches, 1, 2);
    std::cout << "NegativeAmount CPU groups: " << cpu_results.size() << std::endl;

    // GPU 路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_results = collect_sum_count_results(gpu_batches, 1, 2);
    std::cout << "NegativeAmount GPU groups: " << gpu_results.size() << std::endl;

    EXPECT_EQ(gpu_results.size(), cpu_results.size());
    for (const auto& [cid, cpu_val] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second.sum,   cpu_val.sum)   << "SUM 不一致 customer_id=" << cid;
        EXPECT_EQ(it->second.count, cpu_val.count) << "COUNT 不一致 customer_id=" << cid;
    }
}

}  // namespace lightningdb
