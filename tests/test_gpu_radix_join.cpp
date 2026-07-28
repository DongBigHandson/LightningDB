// Task 1 (gpu-comprehensive-expansion): Radix Partition Hash Join 测试
//
// 测试内容：
//   1. Radix Partition 正确性：10M × 1.1M 行 Join，V2(radix) 结果与 V1(原路径) 一致
//   2. Radix Partition 性能：10M × 1.1M 行 Join 耗时对比 V1 vs V2
//   3. 小数据量走原路径：build_size <= 1M 时不走 Radix，结果正确
//
// 数据模型：orders(probe) JOIN customers(build)
//   left  (orders):    {id, customer_id}，customer_id = id % build_size
//   right (customers): {id, val}，id = 0..build_size-1
//   Join: left.customer_id = right.id（每个 left 行恰好匹配 1 个 right 行）

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

#include "executor/join/gpu_hash_join_v1.h"
#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
#include "executor/join/gpu_hash_join_v2.h"
#endif
#include "executor/scan/scan_operator.h"
#include "storage/table/table.h"

namespace lightningdb {

namespace {

// ===================== 表构造辅助 =====================

// 创建 left 表（probe side）：id INT64, customer_id INT64
// customer_id = id % mod，确保每个 left 行都能匹配到 right 表
static std::unique_ptr<Table> make_orders_table(int64_t n, int64_t mod) {
    Schema schema({{"id", TypeId::INT64}, {"customer_id", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    for (int64_t i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_int64(1, i % mod);
    }
    return table;
}

// 创建 right 表（build side）：id INT64, val INT64
// id = 0..n-1, val = id * 10
static std::unique_ptr<Table> make_customers_table(int64_t n) {
    Schema schema({{"id", TypeId::INT64}, {"val", TypeId::INT64}});
    auto table = std::make_unique<Table>("customers", std::move(schema));
    for (int64_t i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_int64(1, i * 10);
    }
    return table;
}

// 构造输出 schema（left + right，重名列加 _right 后缀）
static Schema make_join_schema(const Schema& left_schema, const Schema& right_schema) {
    std::vector<ColumnDef> out_cols;
    out_cols.reserve(left_schema.column_count() + right_schema.column_count());
    for (const auto& col : left_schema.columns()) out_cols.push_back(col);
    for (const auto& col : right_schema.columns()) {
        std::string name = col.name;
        if (left_schema.find_column(name) >= 0) name = name + "_right";
        out_cols.push_back({name, col.type});
    }
    return Schema(std::move(out_cols));
}

// 运行 join 算子，收集所有 (left.id, right.id) 匹配对，返回耗时(ms)
// column 0 = left.id, column 2 = right.id（重命名为 id_right）
static long long run_join_collect(Operator& join,
                                  std::vector<std::pair<int64_t, int64_t>>& result) {
    result.clear();
    auto t_start = std::chrono::high_resolution_clock::now();
    while (true) {
        Batch b = join.next();
        if (b.empty()) break;
        auto* left_id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* right_id_col = static_cast<Int64Column*>(b.columns[2]);
        for (size_t i = 0; i < b.num_rows; i++) {
            result.emplace_back(left_id_col->get(i), right_id_col->get(i));
        }
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
}

}  // namespace

// ===================== 测试 1：小数据量走原路径（build <= 1M）=====================

#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
TEST(GpuRadixJoin, SmallDataOriginalPath) {
    // build = 1000 行（< 1M 阈值，V2 走原全局 hash table 路径）
    // probe = 10000 行
    const int64_t build_n = 1000;
    const int64_t probe_n = 10000;
    auto left_table = make_orders_table(probe_n, build_n);
    auto right_table = make_customers_table(build_n);

    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    auto left = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    GpuHashJoinV2 v2(std::move(left), std::move(right),
                     "customer_id", "id", "inner", std::move(out_schema));

    std::vector<std::pair<int64_t, int64_t>> result;
    auto ms = run_join_collect(v2, result);

    // 每个 probe 行匹配 1 个 build 行 → probe_n 行
    EXPECT_EQ(result.size(), static_cast<size_t>(probe_n));
    std::cout << "SmallData (build=" << build_n << ", probe=" << probe_n
              << "): " << ms << " ms" << std::endl;

    // 验证部分行数据：left.id = i, right.id = i % build_n
    bool data_ok = true;
    for (int64_t i = 0; i < probe_n; i++) {
        if (result[i].first != i || result[i].second != i % build_n) {
            data_ok = false;
            break;
        }
    }
    // 顺序可能因 GPU atomicAdd 不确定，排序后比较
    if (!data_ok) {
        auto sorted = result;
        std::sort(sorted.begin(), sorted.end());
        for (int64_t i = 0; i < probe_n; i++) {
            EXPECT_EQ(sorted[i].first, i);
            EXPECT_EQ(sorted[i].second, i % build_n);
        }
    } else {
        SUCCEED();
    }
}
#endif

// ===================== 测试 2：Radix 正确性 + 性能（10M × 1.1M）=====================

#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
TEST(GpuRadixJoin, RadixCorrectnessAndBenchmark) {
    // build = 1.1M 行（> 1M 阈值，V2 走 Radix Partition 路径）
    // probe = 10M 行
    const int64_t build_n = 1'100'000;
    const int64_t probe_n = 10'000'000;

    std::cout << "构建测试数据: build=" << build_n << " probe=" << probe_n << std::endl;
    auto left_table = make_orders_table(probe_n, build_n);
    auto right_table = make_customers_table(build_n);

    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    // ---- V1（原路径：全局 hash table）----
    {
        auto left = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
        auto right = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
        GpuHashJoinV1 v1(std::move(left), std::move(right),
                         "customer_id", "id", "inner", out_schema);

        std::vector<std::pair<int64_t, int64_t>> v1_result;
        auto v1_ms = run_join_collect(v1, v1_result);
        std::cout << "V1 (原路径)  " << probe_n / 1'000'000.0 << "M x "
                  << build_n / 1'000'000.0 << "M: " << v1_ms << " ms ("
                  << v1_result.size() << " rows)" << std::endl;

        // 期望每个 probe 行匹配 1 个 build 行 → probe_n 行
        ASSERT_EQ(v1_result.size(), static_cast<size_t>(probe_n));

        // ---- V2（Radix Partition 路径）----
        auto left2 = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
        auto right2 = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
        GpuHashJoinV2 v2(std::move(left2), std::move(right2),
                         "customer_id", "id", "inner", std::move(out_schema));

        std::vector<std::pair<int64_t, int64_t>> v2_result;
        auto v2_ms = run_join_collect(v2, v2_result);
        std::cout << "V2 (Radix)   " << probe_n / 1'000'000.0 << "M x "
                  << build_n / 1'000'000.0 << "M: " << v2_ms << " ms ("
                  << v2_result.size() << " rows)" << std::endl;

        // 行数一致
        ASSERT_EQ(v2_result.size(), v1_result.size())
            << "Radix Partition 结果行数与原路径不一致";

        // 排序后逐行对比（GPU atomicAdd 顺序不确定）
        std::sort(v1_result.begin(), v1_result.end());
        std::sort(v2_result.begin(), v2_result.end());
        for (size_t i = 0; i < v1_result.size(); i++) {
            ASSERT_EQ(v2_result[i].first, v1_result[i].first)
                << "left.id 不一致 at " << i;
            ASSERT_EQ(v2_result[i].second, v1_result[i].second)
                << "right.id 不一致 at " << i;
        }

        // 打印加速比
        if (v2_ms > 0) {
            double speedup = static_cast<double>(v1_ms) / static_cast<double>(v2_ms);
            std::cout << "Radix Partition 加速比: " << speedup << "x" << std::endl;
        }

        // 宽松性能断言：V2(Radix) 不应比 V1 慢太多（允许抖动）
        // 目标是 2-5x 加速，但测试环境可能不同，这里只做不退化的下限检查
        EXPECT_LE(v2_ms, v1_ms * 2)
            << "Radix 路径明显慢于原路径，V1=" << v1_ms << "ms V2=" << v2_ms << "ms";
    }
}
#endif

// ===================== 测试 3：Radix 正确性（LEFT JOIN，中等规模）=====================
// 验证 Radix 路径下 LEFT JOIN 的正确性

#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
TEST(GpuRadixJoin, RadixLeftJoinCorrectness) {
    // build = 1.1M 行（> 1M，触发 Radix），但 build 的 id 范围 0..1.099M
    // probe 的 customer_id 范围 0..1.2M，其中 1.1M..1.2M 在 build 中不存在 → LEFT JOIN 未命中
    const int64_t build_n = 1'100'000;
    const int64_t probe_n = 1'200'000;  // probe 用 1.2M，控制测试时长
    const int64_t customer_range = 1'200'000;  // customer_id = i % 1.2M

    auto left_table = make_orders_table(probe_n, customer_range);
    auto right_table = make_customers_table(build_n);

    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    // V1 LEFT JOIN（原路径参考）
    auto left1 = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right1 = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    GpuHashJoinV1 v1(std::move(left1), std::move(right1),
                     "customer_id", "id", "left", out_schema);
    std::vector<std::pair<int64_t, int64_t>> v1_result;
    run_join_collect(v1, v1_result);

    // V2 LEFT JOIN（Radix 路径）
    auto left2 = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right2 = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    GpuHashJoinV2 v2(std::move(left2), std::move(right2),
                     "customer_id", "id", "left", std::move(out_schema));
    std::vector<std::pair<int64_t, int64_t>> v2_result;
    run_join_collect(v2, v2_result);

    // LEFT JOIN：每个 probe 行都输出（命中或未命中）
    ASSERT_EQ(v1_result.size(), static_cast<size_t>(probe_n));
    ASSERT_EQ(v2_result.size(), v1_result.size())
        << "Radix LEFT JOIN 结果行数与原路径不一致";

    // 统计未命中数（right.id = INT64_MIN 表示 NULL）
    const int64_t NULL_SENTINEL = std::numeric_limits<int64_t>::min();
    size_t v1_null = 0, v2_null = 0;
    for (const auto& p : v1_result) if (p.second == NULL_SENTINEL) v1_null++;
    for (const auto& p : v2_result) if (p.second == NULL_SENTINEL) v2_null++;

    std::cout << "LEFT JOIN: v1_null=" << v1_null << " v2_null=" << v2_null << std::endl;
    EXPECT_EQ(v2_null, v1_null)
        << "Radix LEFT JOIN 未命中数与原路径不一致";

    // 排序后逐行对比
    std::sort(v1_result.begin(), v1_result.end());
    std::sort(v2_result.begin(), v2_result.end());
    for (size_t i = 0; i < v1_result.size(); i++) {
        EXPECT_EQ(v2_result[i].first, v1_result[i].first) << "left.id 不一致 at " << i;
        EXPECT_EQ(v2_result[i].second, v1_result[i].second) << "right.id 不一致 at " << i;
    }
}
#endif

}  // namespace lightningdb
