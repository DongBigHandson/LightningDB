// Task 2 (gpu-kernel-warp-optimize): Q1 标量聚合走 CUB 原语 单元测试
//
// 测试覆盖：
//   1. CubReduceCorrectness — 5M 行 Q1 等价查询（SUM/COUNT/AVG/MIN/MAX），
//      验证 CUB 路径结果与 CPU 基准完全一致
//   2. CubReduceMultiCol — Q1 多 agg col（SUM(amount), SUM(customer_id), COUNT(*)）
//   3. CubReduceSmallData — 小数据（单 chunk）也走 CUB 路径，结果正确
//   4. CubReduceSingleAgg — 单个聚合（仅 SUM）结果正确
//   5. CubReduceResultConsistency — 同一查询多次执行结果一致（稳定性）
//
// 说明：Q1 无 GROUP BY 无 Filter，GpuAggOperator 中走 next_scalar_cub_chunk_pipelined()
// 路径（cub::DeviceReduce::Sum/Min/Max），不走 perfect_hash_agg_kernel。
// 通过 Executor API 触发，对比 CPU 基准验证正确性。

#include <gtest/gtest.h>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include "executor/expr/expr.h"
#include "executor/pipeline/pipeline.h"
#include "storage/catalog/catalog.h"
#include "storage/column/column.h"
#include "storage/table/table.h"

namespace lightningdb {

// ===================== 辅助函数 =====================

// LCG 随机数（与 test_gpu_chunk_pipeline.cpp / comparison_bench.cpp 一致）
static uint64_t lcg_state = 12345;
static uint64_t lcg_rand(uint64_t range) {
    if (range == 0) return 0;
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (lcg_state >> 32) % range;
}

// 创建 orders 表：customer_id INT64, amount INT64
// customer_id ∈ [0, num_customers-1]，amount ∈ [amount_base, amount_base+amount_range)
static std::unique_ptr<Table> make_orders_table(int num_rows, int num_customers,
                                                  int amount_base = 100,
                                                  int amount_range = 9901) {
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

// Q1 结果结构（标量聚合，1 行）
struct Q1Result {
    int64_t sum = 0;
    int64_t count = 0;
    double avg = 0.0;
    int64_t min = 0;
    int64_t max = 0;
};

// 从 Batch 结果提取 Q1 标量聚合结果
// 列顺序：SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount)
static Q1Result extract_q1_result(const std::vector<Batch>& batches) {
    Q1Result r;
    if (batches.empty() || batches[0].num_rows == 0) return r;
    const Batch& b = batches[0];
    if (b.columns.size() >= 1) r.sum   = static_cast<Int64Column*>(b.columns[0])->get(0);
    if (b.columns.size() >= 2) r.count = static_cast<Int64Column*>(b.columns[1])->get(0);
    if (b.columns.size() >= 3) r.avg   = static_cast<DoubleColumn*>(b.columns[2])->get(0);
    if (b.columns.size() >= 4) r.min   = static_cast<Int64Column*>(b.columns[3])->get(0);
    if (b.columns.size() >= 5) r.max   = static_cast<Int64Column*>(b.columns[4])->get(0);
    return r;
}

// 多 col Q1 结果（SUM(amount), SUM(customer_id), COUNT(*)）
struct Q1MultiColResult {
    int64_t sum_amount = 0;
    int64_t sum_customer = 0;
    int64_t count = 0;
};

static Q1MultiColResult extract_q1_multicol_result(const std::vector<Batch>& batches) {
    Q1MultiColResult r;
    if (batches.empty() || batches[0].num_rows == 0) return r;
    const Batch& b = batches[0];
    if (b.columns.size() >= 1) r.sum_amount  = static_cast<Int64Column*>(b.columns[0])->get(0);
    if (b.columns.size() >= 2) r.sum_customer = static_cast<Int64Column*>(b.columns[1])->get(0);
    if (b.columns.size() >= 3) r.count       = static_cast<Int64Column*>(b.columns[2])->get(0);
    return r;
}

// ===================== 测试用例 =====================

// 测试 1：5M 行 Q1 正确性（SUM/COUNT/AVG/MIN/MAX）
// 5M 行 / 65536 = ~77 chunks，触发 CUB 路径逐 chunk 拷贝 + 完整 reduction
TEST(GpuCubReduce, CubReduceCorrectness) {
    const int N = 5'000'000;          // 5M 行
    const int NUM_CUSTOMERS = 10'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) "
        "FROM orders";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_result = extract_q1_result(cpu_exec.execute_sql(sql));
    std::cout << "CPU Q1: SUM=" << cpu_result.sum << " COUNT=" << cpu_result.count
              << " AVG=" << cpu_result.avg << " MIN=" << cpu_result.min
              << " MAX=" << cpu_result.max << std::endl;

    // GPU CUB 路径（无 GROUP BY 无 Filter → 自动走 next_scalar_cub_chunk_pipelined）
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_result = extract_q1_result(gpu_exec.execute_sql(sql));
    std::cout << "GPU Q1 (CUB): SUM=" << gpu_result.sum << " COUNT=" << gpu_result.count
              << " AVG=" << gpu_result.avg << " MIN=" << gpu_result.min
              << " MAX=" << gpu_result.max << std::endl;

    // 验证结果完全一致
    EXPECT_EQ(gpu_result.sum,   cpu_result.sum)   << "SUM 不一致";
    EXPECT_EQ(gpu_result.count, cpu_result.count) << "COUNT 不一致";
    EXPECT_EQ(gpu_result.min,   cpu_result.min)   << "MIN 不一致";
    EXPECT_EQ(gpu_result.max,   cpu_result.max)   << "MAX 不一致";
    // AVG 是浮点数，用相对误差比较
    if (cpu_result.count > 0) {
        double ref = cpu_result.avg;
        double got = gpu_result.avg;
        double rel_err = std::abs(got - ref) / std::max(std::abs(ref), 1.0);
        EXPECT_LT(rel_err, 1e-9) << "AVG 相对误差过大: CPU=" << ref << " GPU=" << got;
    }
}

// 测试 2：Q1 多 agg col（SUM(amount), SUM(customer_id), COUNT(*)）
// 每个 agg col 独立做 CUB reduction，验证多 col 路径正确
TEST(GpuCubReduce, CubReduceMultiCol) {
    const int N = 5'000'000;
    const int NUM_CUSTOMERS = 10'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT SUM(amount), SUM(customer_id), COUNT(*) FROM orders";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_result = extract_q1_multicol_result(cpu_exec.execute_sql(sql));
    std::cout << "CPU Q1 multi-col: SUM(amount)=" << cpu_result.sum_amount
              << " SUM(customer_id)=" << cpu_result.sum_customer
              << " COUNT=" << cpu_result.count << std::endl;

    // GPU CUB 路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_result = extract_q1_multicol_result(gpu_exec.execute_sql(sql));
    std::cout << "GPU Q1 multi-col (CUB): SUM(amount)=" << gpu_result.sum_amount
              << " SUM(customer_id)=" << gpu_result.sum_customer
              << " COUNT=" << gpu_result.count << std::endl;

    EXPECT_EQ(gpu_result.sum_amount,   cpu_result.sum_amount)   << "SUM(amount) 不一致";
    EXPECT_EQ(gpu_result.sum_customer, cpu_result.sum_customer) << "SUM(customer_id) 不一致";
    EXPECT_EQ(gpu_result.count,        cpu_result.count)        << "COUNT 不一致";
}

// 测试 3：小数据（单 chunk）也走 CUB 路径，结果正确
// CUB 路径不限制 chunk 数，单 chunk 也能正常工作
TEST(GpuCubReduce, CubReduceSmallData) {
    const int N = 50'000;  // < 65536，只有 1 个 chunk
    const int NUM_CUSTOMERS = 1'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT SUM(amount), COUNT(*), MIN(amount), MAX(amount) FROM orders";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_result = extract_q1_result(cpu_exec.execute_sql(sql));

    // GPU CUB 路径（单 chunk 也走 CUB）
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_result = extract_q1_result(gpu_exec.execute_sql(sql));

    EXPECT_EQ(gpu_result.sum,   cpu_result.sum)   << "SUM 不一致";
    EXPECT_EQ(gpu_result.count, cpu_result.count) << "COUNT 不一致";
    EXPECT_EQ(gpu_result.min,   cpu_result.min)   << "MIN 不一致";
    EXPECT_EQ(gpu_result.max,   cpu_result.max)   << "MAX 不一致";
}

// 测试 4：单个聚合（仅 SUM）结果正确
TEST(GpuCubReduce, CubReduceSingleAgg) {
    const int N = 3'000'000;
    const int NUM_CUSTOMERS = 10'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql = "SELECT SUM(amount) FROM orders";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    int64_t cpu_sum = 0;
    if (!cpu_batches.empty() && cpu_batches[0].num_rows > 0) {
        cpu_sum = static_cast<Int64Column*>(cpu_batches[0].columns[0])->get(0);
    }

    // GPU CUB 路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    int64_t gpu_sum = 0;
    if (!gpu_batches.empty() && gpu_batches[0].num_rows > 0) {
        gpu_sum = static_cast<Int64Column*>(gpu_batches[0].columns[0])->get(0);
    }

    EXPECT_EQ(gpu_sum, cpu_sum) << "单个 SUM 不一致";
}

// 测试 5：结果稳定性（同一查询多次执行结果一致）
TEST(GpuCubReduce, CubReduceResultConsistency) {
    const int N = 3'000'000;
    const int NUM_CUSTOMERS = 10'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) "
        "FROM orders";

    // 第一次执行
    Executor gpu_exec1(&catalog);
    gpu_exec1.set_force_gpu(true);
    auto result1 = extract_q1_result(gpu_exec1.execute_sql(sql));

    // 第二次执行
    Executor gpu_exec2(&catalog);
    gpu_exec2.set_force_gpu(true);
    auto result2 = extract_q1_result(gpu_exec2.execute_sql(sql));

    EXPECT_EQ(result1.sum,   result2.sum)   << "两次执行 SUM 不一致";
    EXPECT_EQ(result1.count, result2.count) << "两次执行 COUNT 不一致";
    EXPECT_EQ(result1.min,   result2.min)   << "两次执行 MIN 不一致";
    EXPECT_EQ(result1.max,   result2.max)   << "两次执行 MAX 不一致";
    EXPECT_DOUBLE_EQ(result1.avg, result2.avg) << "两次执行 AVG 不一致";
}

}  // namespace lightningdb
