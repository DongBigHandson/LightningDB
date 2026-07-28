// Task 4 (多查询并发) 单元测试
//
// 测试覆盖：
//   1. ConcurrentFourQ1 — 4 个 Q1 查询并发执行，结果与串行执行完全一致
//   2. ConcurrentFourDifferent — 4 个不同查询（Q1/Q2/Q3/Q1）并发，结果正确
//   3. ConcurrentVsSerialResults — 并发结果与串行结果逐一比对
//   4. MaxConcurrencyConfig — set_max_concurrency 可配置，默认 4
//
// 说明：
// - GPU 输出顺序非确定，GROUP BY 测试用 map<key, values> 做无序比较
// - 并发测试用 execute_sql_concurrent 接口，内部自动分配 stream 对
// - 串行结果作为 ground truth，并发结果必须与之完全一致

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

#ifdef LIGHTNINGDB_USE_GPU
#include "gpu/stream/stream_manager.cuh"
#endif

namespace lightningdb {

// ===================== 辅助函数 =====================

// LCG 随机数（与 comparison_bench.cpp / test_gpu_pipeline.cpp 一致）
static uint64_t lcg_state = 12345;
static uint64_t lcg_rand(uint64_t range) {
    if (range == 0) return 0;
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (lcg_state >> 32) % range;
}

// 创建 orders 表：order_id INT64, customer_id INT64, amount INT64
// customer_id ∈ [0, num_customers-1]，amount ∈ [100, 100+amount_range)
static std::unique_ptr<Table> make_orders_table(int num_rows, int num_customers,
                                                  int amount_base = 100,
                                                  int amount_range = 9900) {
    Schema schema({{"order_id", TypeId::INT64},
                   {"customer_id", TypeId::INT64},
                   {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    lcg_state = 12345;  // 固定种子，保证可复现
    for (int i = 0; i < num_rows; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, i + 1);                                    // order_id
        chunk->append_int64(1, static_cast<int64_t>(lcg_rand(num_customers)));
        chunk->append_int64(2, amount_base + static_cast<int64_t>(lcg_rand(amount_range)));
    }
    return table;
}

// 从 batch 结果收集标量聚合（Q1 格式：SUM, COUNT, AVG, MIN, MAX）
// Q1 只有一行结果，提取第一行的 5 个聚合值
struct Q1Result {
    int64_t sum;
    int64_t count;
    double avg;
    int64_t min;
    int64_t max;
};

static Q1Result collect_q1(const std::vector<Batch>& batches) {
    Q1Result r{0, 0, 0.0, 0, 0};
    for (const auto& b : batches) {
        if (b.num_rows == 0) continue;
        auto* sum_col = static_cast<Int64Column*>(b.columns[0]);
        auto* cnt_col = static_cast<Int64Column*>(b.columns[1]);
        // AVG 列是 DOUBLE 类型，用 DoubleColumn 读取
        auto* avg_col = static_cast<DoubleColumn*>(b.columns[2]);
        auto* min_col = static_cast<Int64Column*>(b.columns[3]);
        auto* max_col = static_cast<Int64Column*>(b.columns[4]);
        r.sum = sum_col->get(0);
        r.count = cnt_col->get(0);
        r.avg = avg_col->get(0);
        r.min = min_col->get(0);
        r.max = max_col->get(0);
    }
    return r;
}

// 从 batch 结果收集到 map（Q2/Q3 格式：customer_id, SUM(amount)）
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

// ===================== 测试用例 =====================

// 测试 1：4 个 Q1 查询并发执行，结果与串行执行完全一致
// Q1: SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) FROM orders
TEST(ConcurrentTest, ConcurrentFourQ1) {
    const int N = 1'000'000;          // 100万行，足够触发 GPU 路径
    const int NUM_CUSTOMERS = 10'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) "
        "FROM orders";

    // 串行执行 4 次（ground truth）
    Executor serial_exec(&catalog);
    serial_exec.set_force_gpu(true);
    auto serial1 = collect_q1(serial_exec.execute_sql(sql));
    auto serial2 = collect_q1(serial_exec.execute_sql(sql));
    auto serial3 = collect_q1(serial_exec.execute_sql(sql));
    auto serial4 = collect_q1(serial_exec.execute_sql(sql));

    // 串行结果应一致
    EXPECT_EQ(serial1.sum, serial2.sum);
    EXPECT_EQ(serial1.count, serial2.count);
    EXPECT_EQ(serial1.min, serial2.min);
    EXPECT_EQ(serial1.max, serial2.max);

    // 并发执行 4 个 Q1
    Executor concurrent_exec(&catalog);
    concurrent_exec.set_force_gpu(true);
    concurrent_exec.set_max_concurrency(4);
    std::vector<std::string> sqls = {sql, sql, sql, sql};
    auto concurrent_results = concurrent_exec.execute_sql_concurrent(sqls);

    ASSERT_EQ(concurrent_results.size(), 4u);

    // 每个并发结果都与串行结果一致
    for (size_t i = 0; i < 4; i++) {
        auto r = collect_q1(concurrent_results[i]);
        EXPECT_EQ(r.sum, serial1.sum) << "并发查询 " << i << " SUM 不一致";
        EXPECT_EQ(r.count, serial1.count) << "并发查询 " << i << " COUNT 不一致";
        EXPECT_EQ(r.min, serial1.min) << "并发查询 " << i << " MIN 不一致";
        EXPECT_EQ(r.max, serial1.max) << "并发查询 " << i << " MAX 不一致";
    }

    std::cout << "Q1 串行 SUM=" << serial1.sum << " COUNT=" << serial1.count
              << " MIN=" << serial1.min << " MAX=" << serial1.max << "\n";
}

// 测试 2：4 个不同查询（Q1/Q2/Q3/Q1）并发，结果正确
// Q1: 标量聚合（SUM/COUNT/AVG/MIN/MAX）
// Q2: GROUP BY customer_id, SUM(amount), COUNT(*)
// Q3: WHERE amount > 5000 GROUP BY customer_id, SUM(amount)
TEST(ConcurrentTest, ConcurrentFourDifferent) {
    const int N = 1'000'000;
    const int NUM_CUSTOMERS = 10'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string q1 =
        "SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) "
        "FROM orders";
    const std::string q2 =
        "SELECT customer_id, SUM(amount), COUNT(*) FROM orders GROUP BY customer_id";
    const std::string q3 =
        "SELECT customer_id, SUM(amount) FROM orders WHERE amount > 5000 "
        "GROUP BY customer_id";

    // 串行执行（ground truth）
    Executor serial_exec(&catalog);
    serial_exec.set_force_gpu(true);
    auto serial_q1 = collect_q1(serial_exec.execute_sql(q1));
    auto serial_q2 = collect_sum_results(serial_exec.execute_sql(q2));
    auto serial_q3 = collect_sum_results(serial_exec.execute_sql(q3));

    // 并发执行 4 个不同查询
    Executor concurrent_exec(&catalog);
    concurrent_exec.set_force_gpu(true);
    concurrent_exec.set_max_concurrency(4);
    std::vector<std::string> sqls = {q1, q2, q3, q1};
    auto results = concurrent_exec.execute_sql_concurrent(sqls);

    ASSERT_EQ(results.size(), 4u);

    // 验证 Q1（results[0]）
    {
        auto r = collect_q1(results[0]);
        EXPECT_EQ(r.sum, serial_q1.sum);
        EXPECT_EQ(r.count, serial_q1.count);
        EXPECT_EQ(r.min, serial_q1.min);
        EXPECT_EQ(r.max, serial_q1.max);
    }

    // 验证 Q2（results[1]）
    {
        auto r = collect_sum_results(results[1]);
        EXPECT_EQ(r.size(), serial_q2.size());
        int mismatches = 0;
        for (const auto& [cid, sum] : serial_q2) {
            auto it = r.find(cid);
            if (it == r.end()) {
                ADD_FAILURE() << "Q2 并发结果缺少 customer_id=" << cid;
                mismatches++;
            } else if (it->second != sum) {
                ADD_FAILURE() << "Q2 SUM 不一致 cid=" << cid
                              << " serial=" << sum << " concurrent=" << it->second;
                mismatches++;
            }
        }
        EXPECT_EQ(mismatches, 0);
    }

    // 验证 Q3（results[2]）
    {
        auto r = collect_sum_results(results[2]);
        EXPECT_EQ(r.size(), serial_q3.size());
        int mismatches = 0;
        for (const auto& [cid, sum] : serial_q3) {
            auto it = r.find(cid);
            if (it == r.end()) {
                ADD_FAILURE() << "Q3 并发结果缺少 customer_id=" << cid;
                mismatches++;
            } else if (it->second != sum) {
                ADD_FAILURE() << "Q3 SUM 不一致 cid=" << cid
                              << " serial=" << sum << " concurrent=" << it->second;
                mismatches++;
            }
        }
        EXPECT_EQ(mismatches, 0);
    }

    // 验证第二个 Q1（results[3]）
    {
        auto r = collect_q1(results[3]);
        EXPECT_EQ(r.sum, serial_q1.sum);
        EXPECT_EQ(r.count, serial_q1.count);
        EXPECT_EQ(r.min, serial_q1.min);
        EXPECT_EQ(r.max, serial_q1.max);
    }

    std::cout << "Q2 groups: " << serial_q2.size() << ", Q3 groups: " << serial_q3.size() << "\n";
}

// 测试 3：set_max_concurrency 配置验证
TEST(ConcurrentTest, MaxConcurrencyConfig) {
    Executor exec(nullptr);
    // 默认值 4
    EXPECT_EQ(exec.get_max_concurrency(), 4u);
    // 设置为 2
    exec.set_max_concurrency(2);
    EXPECT_EQ(exec.get_max_concurrency(), 2u);
    // 设置为 8
    exec.set_max_concurrency(8);
    EXPECT_EQ(exec.get_max_concurrency(), 8u);
}

// 测试 4：GpuStreamManager 并发 stream 池 API
TEST(ConcurrentTest, StreamManagerConcurrentPool) {
#ifdef LIGHTNINGDB_USE_GPU
    auto& mgr = GpuStreamManager::instance();

    // 默认 max_concurrency = 4，concurrent_streams = 8
    EXPECT_EQ(mgr.get_max_concurrency(), 4u);
    EXPECT_EQ(mgr.num_concurrent_streams(), 8u);

    // 默认 concurrent_slot = -1（非并发模式）
    EXPECT_EQ(mgr.get_concurrent_slot(), -1);

    // 设置 slot 0：get_stream(0/1) 返回并发 stream 对 0
    mgr.set_concurrent_slot(0);
    cudaStream_t s0 = mgr.get_stream(0);
    cudaStream_t s1 = mgr.get_stream(1);
    EXPECT_NE(s0, nullptr);
    EXPECT_NE(s1, nullptr);
    EXPECT_NE(s0, s1);  // 同一 slot 的两条 stream 应不同

    // 设置 slot 1：get_stream(0/1) 返回不同的 stream 对
    mgr.set_concurrent_slot(1);
    cudaStream_t s2 = mgr.get_stream(0);
    cudaStream_t s3 = mgr.get_stream(1);
    EXPECT_NE(s2, s0);  // 不同 slot 的 stream 应不同
    EXPECT_NE(s3, s1);
    EXPECT_NE(s2, s3);

    // 清除 slot：恢复非并发模式
    mgr.clear_concurrent_slot();
    EXPECT_EQ(mgr.get_concurrent_slot(), -1);
    // 非并发模式下 get_stream(0) 返回原有 2-stream 池的第 0 条
    cudaStream_t default_s0 = mgr.get_stream(0);
    EXPECT_NE(default_s0, s0);  // 与并发池的 stream 不同

    // 越界 slot 应抛异常
    EXPECT_THROW(mgr.set_concurrent_slot(100), std::out_of_range);

    // synchronize_all_concurrent 不抛异常
    EXPECT_NO_THROW(mgr.synchronize_all_concurrent());
#endif
}

}  // namespace lightningdb
