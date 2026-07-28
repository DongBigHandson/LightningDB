// Task 2 (gpu-chunk-pipeline): chunk 级流式聚合单元测试
//
// 测试覆盖：
//   1. ChunkPipelineCorrectness — 5M 行 Q3 等价查询（amount > 5000），
//      多 chunk（~77 chunks × 65536 行）触发 chunk 流水线路径，
//      验证结果与 CPU 基准完全一致
//   2. ChunkPipelineMultiAggs — chunk 流水线下多聚合（SUM/COUNT/MIN/MAX）正确性
//   3. ChunkPipelineSingleChunkFallback — 单 chunk 数据走原同步路径，结果正确
//   4. ChunkPipelineResultConsistency — 同一查询多次执行结果一致（稳定性）
//   5. ChunkPipelineNoFilter — 无 WHERE 子句（child 直接为 Scan）的 chunk 流水线
//
// 说明：GPU 输出顺序非确定，所有 GROUP BY 测试用 map<key, values> 做无序比较。
// chunk 流水线在 GpuAggOperator 中自动触发（child 为 GpuScanOperator/Filter→Scan
// 且 chunk 数 > 1 且值域 ≤ 2^20 时）。
//
// 注：Chunk::kMaxRows = 65536，5M 行产生 ~77 个 chunk，充分测试流水线双缓冲。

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

// LCG 随机数（与 test_gpu_pipeline.cpp / test_gpu_fused_filter_agg.cpp 一致）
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

// 从 batch 结果收集到 map（Q3 格式：customer_id, SUM(amount)）
static std::map<int64_t, int64_t> collect_sum_results(
    const std::vector<Batch>& batches) {
    std::map<int64_t, int64_t> results;
    for (const auto& b : batches) {
        if (b.num_rows == 0 || b.columns.size() < 2) continue;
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
        if (b.num_rows == 0 || b.columns.size() < 5) continue;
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

// 测试 1：多 chunk 流水线正确性（5M 行 Q3：amount > 5000）
// 5M 行 / 65536 = ~77 chunks，触发 chunk 流水线双缓冲路径
TEST(GpuChunkPipeline, ChunkPipelineCorrectness) {
    const int N = 5'000'000;          // 5M 行 → ~77 chunks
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

    // GPU chunk 流水线路径（多 chunk 自动触发）
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_results = collect_sum_results(gpu_batches);
    std::cout << "GPU chunk pipeline Q3 groups: " << gpu_results.size() << std::endl;

    // group 数一致
    EXPECT_EQ(gpu_results.size(), cpu_results.size());

    // 每个 group 的 SUM 完全一致
    int mismatches = 0;
    for (const auto& [cid, cpu_sum] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        if (it->second != cpu_sum) {
            mismatches++;
            if (mismatches <= 5) {
                std::cerr << "SUM 不一致 customer_id=" << cid
                          << " CPU=" << cpu_sum << " GPU=" << it->second << std::endl;
            }
        }
    }
    EXPECT_EQ(mismatches, 0) << "共有 " << mismatches << " 个 group 的 SUM 不一致";
}

// 测试 2：chunk 流水线下多聚合（SUM/COUNT/MIN/MAX）
TEST(GpuChunkPipeline, ChunkPipelineMultiAggs) {
    const int N = 5'000'000;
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

    // GPU chunk 流水线路径
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_results = collect_multi_results(gpu_exec.execute_sql(sql));
    std::cout << "GPU chunk pipeline multi-agg groups: " << gpu_results.size() << std::endl;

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

// 测试 3：单 chunk 回退逻辑（数据量 ≤ 65536 行 = 1 chunk，走原同步路径）
TEST(GpuChunkPipeline, ChunkPipelineSingleChunkFallback) {
    const int N = 50'000;  // < 65536，只有 1 个 chunk → 回退原路径
    const int NUM_CUSTOMERS = 1'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount) FROM orders "
        "WHERE amount > 5000 GROUP BY customer_id";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_results = collect_sum_results(cpu_exec.execute_sql(sql));

    // GPU 单 chunk 路径（回退到原同步路径）
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_results = collect_sum_results(gpu_exec.execute_sql(sql));

    EXPECT_EQ(gpu_results.size(), cpu_results.size());
    for (const auto& [cid, cpu_sum] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        EXPECT_EQ(it->second, cpu_sum) << "SUM 不一致 cid=" << cid;
    }
}

// 测试 4：chunk 流水线结果稳定性（同一查询多次执行结果一致）
TEST(GpuChunkPipeline, ChunkPipelineResultConsistency) {
    const int N = 3'000'000;  // ~46 chunks
    const int NUM_CUSTOMERS = 10'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    const std::string sql =
        "SELECT customer_id, SUM(amount) FROM orders "
        "WHERE amount > 5000 GROUP BY customer_id";

    // 第一次执行
    Executor gpu_exec1(&catalog);
    gpu_exec1.set_force_gpu(true);
    auto results1 = collect_sum_results(gpu_exec1.execute_sql(sql));

    // 第二次执行
    Executor gpu_exec2(&catalog);
    gpu_exec2.set_force_gpu(true);
    auto results2 = collect_sum_results(gpu_exec2.execute_sql(sql));

    // 两次结果完全一致
    EXPECT_EQ(results1.size(), results2.size());
    for (const auto& [cid, sum1] : results1) {
        auto it = results2.find(cid);
        ASSERT_NE(it, results2.end()) << "第二次执行缺少 customer_id=" << cid;
        EXPECT_EQ(it->second, sum1) << "两次执行 SUM 不一致 cid=" << cid;
    }
}

// 测试 5：无 WHERE 子句的 chunk 流水线（child 直接为 Scan，无 Filter）
TEST(GpuChunkPipeline, ChunkPipelineNoFilter) {
    const int N = 3'000'000;  // ~46 chunks
    const int NUM_CUSTOMERS = 10'000;
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    // 无 WHERE：child 直接为 GpuScanOperator，走 perfect_hash_agg_kernel
    const std::string sql =
        "SELECT customer_id, SUM(amount) FROM orders GROUP BY customer_id";

    // CPU 基准
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_results = collect_sum_results(cpu_exec.execute_sql(sql));
    std::cout << "CPU no-filter groups: " << cpu_results.size() << std::endl;

    // GPU chunk 流水线路径（无 Filter，child 为 Scan）
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_results = collect_sum_results(gpu_exec.execute_sql(sql));
    std::cout << "GPU no-filter groups: " << gpu_results.size() << std::endl;

    EXPECT_EQ(gpu_results.size(), cpu_results.size());
    int mismatches = 0;
    for (const auto& [cid, cpu_sum] : cpu_results) {
        auto it = gpu_results.find(cid);
        ASSERT_NE(it, gpu_results.end()) << "GPU 缺少 customer_id=" << cid;
        if (it->second != cpu_sum) {
            mismatches++;
            if (mismatches <= 5) {
                std::cerr << "SUM 不一致 cid=" << cid
                          << " CPU=" << cpu_sum << " GPU=" << it->second << std::endl;
            }
        }
    }
    EXPECT_EQ(mismatches, 0);
}

// ===================== Task 1 (gpu-query-optimize-phase2): Q1 标量聚合 chunk 流水线 =====================

// Q1 标量聚合结果（无 GROUP BY，单行结果）
struct ScalarAggResult {
    int64_t sum;
    int64_t count;
    double avg;
    int64_t min;
    int64_t max;
};

// 从 batch 结果收集 Q1 标量聚合结果（5 列：SUM, COUNT, AVG, MIN, MAX）
static ScalarAggResult collect_scalar_results(
    const std::vector<Batch>& batches) {
    ScalarAggResult r{0, 0, 0.0, 0, 0};
    for (const auto& b : batches) {
        if (b.num_rows == 0 || b.columns.size() < 5) continue;
        auto* sum_col   = static_cast<Int64Column*>(b.columns[0]);
        auto* count_col = static_cast<Int64Column*>(b.columns[1]);
        auto* avg_col   = static_cast<DoubleColumn*>(b.columns[2]);
        auto* min_col   = static_cast<Int64Column*>(b.columns[3]);
        auto* max_col   = static_cast<Int64Column*>(b.columns[4]);
        // Q1 标量聚合只输出 1 行
        r.sum   = sum_col->get(0);
        r.count = count_col->get(0);
        r.avg   = avg_col->get(0);
        r.min   = min_col->get(0);
        r.max   = max_col->get(0);
    }
    return r;
}

// 测试 6：Q1 标量聚合走 chunk 流水线（无 GROUP BY）
// 5M 行 / 65536 = ~77 chunks，触发 chunk 流水线路径（value_range=1，单 slot 累加）
// 验证 SUM/COUNT/AVG/MIN/MAX 结果与 CPU 基准完全一致
// 注：chunk_pipeline_fellback_ 为 false 由"结果正确 + benchmark < 50ms"共同确认
//     （回退路径 ~210ms，chunk 流水线 < 50ms，差异显著）
TEST(GpuChunkPipeline, ChunkPipelineScalarAggQ1) {
    const int N = 5'000'000;          // 5M 行 → ~77 chunks
    const int NUM_CUSTOMERS = 10'000;  // 表构造需要（Q1 不使用 customer_id）
    auto table = make_orders_table(N, NUM_CUSTOMERS);
    Catalog catalog;
    catalog.add_table(std::move(table));

    // Q1：标量聚合（无 GROUP BY），5 个聚合函数
    const std::string sql =
        "SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) "
        "FROM orders";

    // CPU 基准（ground truth）
    Executor cpu_exec(&catalog);
    cpu_exec.set_force_cpu(true);
    auto cpu_batches = cpu_exec.execute_sql(sql);
    auto cpu_result = collect_scalar_results(cpu_batches);
    std::cout << "CPU Q1: sum=" << cpu_result.sum << " count=" << cpu_result.count
              << " avg=" << cpu_result.avg << " min=" << cpu_result.min
              << " max=" << cpu_result.max << std::endl;

    // GPU chunk 流水线路径（标量聚合，value_range=1，单 slot 累加）
    Executor gpu_exec(&catalog);
    gpu_exec.set_force_gpu(true);
    auto gpu_batches = gpu_exec.execute_sql(sql);
    auto gpu_result = collect_scalar_results(gpu_batches);
    std::cout << "GPU Q1: sum=" << gpu_result.sum << " count=" << gpu_result.count
              << " avg=" << gpu_result.avg << " min=" << gpu_result.min
              << " max=" << gpu_result.max << std::endl;

    // 验证 GPU 输出 1 行（标量聚合）
    bool gpu_has_row = false;
    for (const auto& b : gpu_batches) {
        if (b.num_rows > 0) {
            gpu_has_row = true;
            EXPECT_EQ(b.num_rows, 1u) << "Q1 标量聚合应输出 1 行";
            break;
        }
    }
    EXPECT_TRUE(gpu_has_row) << "Q1 应输出 1 行结果";

    // 验证各聚合函数结果与 CPU 基准完全一致
    EXPECT_EQ(gpu_result.sum,   cpu_result.sum)   << "SUM 不一致";
    EXPECT_EQ(gpu_result.count, cpu_result.count) << "COUNT 不一致";
    EXPECT_EQ(gpu_result.min,   cpu_result.min)   << "MIN 不一致";
    EXPECT_EQ(gpu_result.max,   cpu_result.max)   << "MAX 不一致";
    EXPECT_DOUBLE_EQ(gpu_result.avg, cpu_result.avg) << "AVG 不一致";
}

}  // namespace lightningdb
