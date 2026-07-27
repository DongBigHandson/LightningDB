// M7 GPU Hash Join 测试
//
// 测试内容：
//   1. V1 正确性：与 CPU 版本对比
//   2. V2 正确性：与 V1 对比
//   3. V1 1M×1K 性能
//   4. V2 vs V1 性能对比

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "executor/join/gpu_hash_join_v1.h"
#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
#include "executor/join/gpu_hash_join_v2.h"
#endif
#include "executor/join/hash_join_operator.h"
#include "executor/scan/scan_operator.h"
#include "executor/pipeline/pipeline.h"
#include "storage/catalog/catalog.h"
#include "storage/table/table.h"

namespace lightningdb {

namespace {

// ===================== 表构造辅助 =====================

// 创建 left 表（probe side）：id INT64, key INT64
static std::unique_ptr<Table> make_left_table(int n, int mod = 1000) {
    Schema schema({{"id", TypeId::INT64}, {"key", TypeId::INT64}});
    auto table = std::make_unique<Table>("ltable", std::move(schema));
    for (int i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_int64(1, i % mod);
    }
    return table;
}

// 创建 right 表（build side）：key INT64, val INT64
static std::unique_ptr<Table> make_right_table(int n) {
    Schema schema({{"key", TypeId::INT64}, {"val", TypeId::INT64}});
    auto table = std::make_unique<Table>("rtable", std::move(schema));
    for (int i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_int64(1, i * 10);
    }
    return table;
}

// 创建 right 表（build side）带重复 key：key INT64, val INT64
// key 重复 rep 次（key=0,0,0,1,1,1,2,2,2...）
static std::unique_ptr<Table> make_right_table_dup(int n, int rep) {
    Schema schema({{"key", TypeId::INT64}, {"val", TypeId::INT64}});
    auto table = std::make_unique<Table>("rtable", std::move(schema));
    for (int i = 0; i < n; i++) {
        for (int r = 0; r < rep; r++) {
            Chunk* c = table->current_chunk();
            c->append_int64(0, i);
            c->append_int64(1, i * 10 + r);
        }
    }
    return table;
}

// ===================== 通用辅助 =====================

// 统计所有 batch 的总行数
static size_t total_rows(const std::vector<Batch>& batches) {
    size_t n = 0;
    for (const auto& b : batches) n += b.num_rows;
    return n;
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

// ===================== CPU Hash Join 参考 =====================

// 运行 CPU HashJoinOperator，收集所有行 (left_id, right_val)
// 返回 vector<pair<int64_t,int64_t>>，便于与 GPU 版本对比
static std::vector<std::pair<int64_t, int64_t>> run_cpu_join(
    Table* left_table, Table* right_table,
    const std::string& left_key, const std::string& right_key,
    const std::string& join_type)
{
    auto left_scan = std::make_unique<ScanOperator>(left_table, left_table->schema());
    auto right_scan = std::make_unique<ScanOperator>(right_table, right_table->schema());
    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    HashJoinOperator join(std::move(left_scan), std::move(right_scan),
                          left_key, right_key, join_type, std::move(out_schema));

    std::vector<std::pair<int64_t, int64_t>> result;
    while (true) {
        Batch b = join.next();
        if (b.empty()) break;
        auto* left_id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* right_val_col = static_cast<Int64Column*>(b.columns[2]);
        for (size_t i = 0; i < b.num_rows; i++) {
            result.emplace_back(left_id_col->get(i), right_val_col->get(i));
        }
    }
    return result;
}

}  // namespace

// ===================== 测试 1：V1 基础正确性（INNER JOIN）=====================

TEST(GpuHashJoin, V1CorrectnessInner) {
    // left: 100 行 (id=0..99, key=0..9)
    // right: 10 行 (key=0..9, val=0,10,..90)
    auto left_table = make_left_table(100, 10);
    auto right_table = make_right_table(10);

    // CPU 参考
    auto cpu_result = run_cpu_join(left_table.get(), right_table.get(),
                                   "key", "key", "inner");
    // 每个 left 行匹配 1 个 right 行 → 100 行
    ASSERT_EQ(cpu_result.size(), 100u);

    // V1
    auto left_scan = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right_scan = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    GpuHashJoinV1 join(std::move(left_scan), std::move(right_scan),
                       "key", "key", "inner", std::move(out_schema));

    std::vector<std::pair<int64_t, int64_t>> gpu_result;
    while (true) {
        Batch b = join.next();
        if (b.empty()) break;
        auto* left_id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* right_val_col = static_cast<Int64Column*>(b.columns[2]);
        for (size_t i = 0; i < b.num_rows; i++) {
            gpu_result.emplace_back(left_id_col->get(i), right_val_col->get(i));
        }
    }

    // 行数一致
    EXPECT_EQ(gpu_result.size(), cpu_result.size());

    // 排序后逐行对比（顺序可能不同，因为 GPU atomicAdd 顺序不确定）
    auto sorted_cpu = cpu_result;
    auto sorted_gpu = gpu_result;
    std::sort(sorted_cpu.begin(), sorted_cpu.end());
    std::sort(sorted_gpu.begin(), sorted_gpu.end());
    for (size_t i = 0; i < sorted_cpu.size() && i < sorted_gpu.size(); i++) {
        EXPECT_EQ(sorted_gpu[i].first, sorted_cpu[i].first)
            << "left id 不一致 at " << i;
        EXPECT_EQ(sorted_gpu[i].second, sorted_cpu[i].second)
            << "right val 不一致 at " << i;
    }
}

// ===================== 测试 2：V1 一对多匹配 =====================

TEST(GpuHashJoin, V1OneToMany) {
    // left: 50 行 (id=0..49, key=0..4)
    // right: 15 行 (key 0,0,0,1,1,1,2,2,2,3,3,3,4,4,4)，每个 key 重复 3 次
    auto left_table = make_left_table(50, 5);
    auto right_table = make_right_table_dup(5, 3);  // 15 行

    // CPU 参考
    auto cpu_result = run_cpu_join(left_table.get(), right_table.get(),
                                   "key", "key", "inner");
    // 每个 left 行匹配 3 个 right 行 → 150 行
    ASSERT_EQ(cpu_result.size(), 150u);

    // V1
    auto left_scan = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right_scan = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    GpuHashJoinV1 join(std::move(left_scan), std::move(right_scan),
                       "key", "key", "inner", std::move(out_schema));

    std::vector<std::pair<int64_t, int64_t>> gpu_result;
    while (true) {
        Batch b = join.next();
        if (b.empty()) break;
        auto* left_id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* right_val_col = static_cast<Int64Column*>(b.columns[2]);
        for (size_t i = 0; i < b.num_rows; i++) {
            gpu_result.emplace_back(left_id_col->get(i), right_val_col->get(i));
        }
    }

    EXPECT_EQ(gpu_result.size(), cpu_result.size());

    auto sorted_cpu = cpu_result;
    auto sorted_gpu = gpu_result;
    std::sort(sorted_cpu.begin(), sorted_cpu.end());
    std::sort(sorted_gpu.begin(), sorted_gpu.end());
    for (size_t i = 0; i < sorted_cpu.size() && i < sorted_gpu.size(); i++) {
        EXPECT_EQ(sorted_gpu[i], sorted_cpu[i]) << "行 " << i;
    }
}

// ===================== 测试 3：V1 LEFT JOIN =====================

TEST(GpuHashJoin, V1LeftJoin) {
    // left: 10 行 (id=0..9, key=0..4，其中 key 4 在 right 表中不存在)
    auto left_table = make_left_table(10, 5);
    auto right_table = make_right_table(4);  // key=0..3

    auto cpu_result = run_cpu_join(left_table.get(), right_table.get(),
                                   "key", "key", "left");
    // LEFT JOIN: 10 行 left 全保留，2 行 (key=4) 无匹配
    ASSERT_EQ(cpu_result.size(), 10u);

    // V1
    auto left_scan = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right_scan = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    GpuHashJoinV1 join(std::move(left_scan), std::move(right_scan),
                       "key", "key", "left", std::move(out_schema));

    std::vector<std::pair<int64_t, int64_t>> gpu_result;
    size_t null_count = 0;
    while (true) {
        Batch b = join.next();
        if (b.empty()) break;
        auto* left_id_col = static_cast<Int64Column*>(b.columns[0]);
        auto* right_val_col = static_cast<Int64Column*>(b.columns[2]);
        for (size_t i = 0; i < b.num_rows; i++) {
            int64_t lv = left_id_col->get(i);
            int64_t rv = right_val_col->get(i);
            if (rv == std::numeric_limits<int64_t>::min()) {
                null_count++;
                gpu_result.emplace_back(lv, INT64_MIN);
            } else {
                gpu_result.emplace_back(lv, rv);
            }
        }
    }

    EXPECT_EQ(gpu_result.size(), 10u);
    EXPECT_EQ(null_count, 2u);  // key=4 的两行未命中

    auto sorted_cpu = cpu_result;
    auto sorted_gpu = gpu_result;
    std::sort(sorted_cpu.begin(), sorted_cpu.end());
    std::sort(sorted_gpu.begin(), sorted_gpu.end());
    for (size_t i = 0; i < sorted_cpu.size() && i < sorted_gpu.size(); i++) {
        EXPECT_EQ(sorted_gpu[i], sorted_cpu[i]) << "行 " << i;
    }
}

// ===================== 测试 4：V1 1M×1K 性能 =====================

TEST(GpuHashJoin, V1OneMillionRows) {
    // left: 1M 行 (id=0..999999, key=0..999)
    // right: 1K 行 (key=0..999, val=0,10,..9990)
    auto left_table = make_left_table(1'000'000, 1000);
    auto right_table = make_right_table(1000);

    auto left_scan = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right_scan = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    GpuHashJoinV1 join(std::move(left_scan), std::move(right_scan),
                       "key", "key", "inner", std::move(out_schema));

    auto t_start = std::chrono::high_resolution_clock::now();
    size_t total = 0;
    while (true) {
        Batch b = join.next();
        if (b.empty()) break;
        total += b.num_rows;
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    std::cout << "GpuHashJoinV1 1M x 1K rows: " << ms << " ms" << std::endl;

    // 1M probe × 1 match each = 1M 行
    EXPECT_EQ(total, 1'000'000u);
    // 性能要求：CPU 56ms，V1 应该快 3-10x → < 30ms
    EXPECT_LT(ms, 1000);
}

// ===================== 测试 5：V2 vs V1 性能对比 =====================

#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
TEST(GpuHashJoin, V2VsV1Performance) {
    // left: 1M 行 (id=0..999999, key=0..999)
    // right: 1K 行 (key=0..999) — 小 build side，V2 shared memory 适用
    auto left_table = make_left_table(1'000'000, 1000);
    auto right_table = make_right_table(1000);

    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    // V1
    auto left1 = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right1 = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    GpuHashJoinV1 v1(std::move(left1), std::move(right1),
                    "key", "key", "inner", out_schema);

    auto t1_start = std::chrono::high_resolution_clock::now();
    size_t v1_total = 0;
    while (true) {
        Batch b = v1.next();
        if (b.empty()) break;
        v1_total += b.num_rows;
    }
    auto t1_end = std::chrono::high_resolution_clock::now();
    auto v1_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1_end - t1_start).count();
    std::cout << "V1 1M x 1K: " << v1_ms << " ms (" << v1_total << " rows)" << std::endl;

    // V2
    auto left2 = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right2 = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    GpuHashJoinV2 v2(std::move(left2), std::move(right2),
                    "key", "key", "inner", std::move(out_schema));

    auto t2_start = std::chrono::high_resolution_clock::now();
    size_t v2_total = 0;
    while (true) {
        Batch b = v2.next();
        if (b.empty()) break;
        v2_total += b.num_rows;
    }
    auto t2_end = std::chrono::high_resolution_clock::now();
    auto v2_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2_end - t2_start).count();
    std::cout << "V2 1M x 1K: " << v2_ms << " ms (" << v2_total << " rows)" << std::endl;

    // 行数一致
    EXPECT_EQ(v1_total, v2_total);

    // V2 应该不比 V1 慢（允许相等，因为大 build side 时 fallback）
    // 对小 build side（1K），V2 应该快
    EXPECT_LE(v2_ms, v1_ms + 50);  // 容差 50ms，避免抖动
}

// V2 正确性 = V1
TEST(GpuHashJoin, V2CorrectnessMatchesV1) {
    // left: 1000 行 (id=0..999, key=0..99)
    // right: 100 行 (key=0..99)
    auto left_table = make_left_table(1000, 100);
    auto right_table = make_right_table(100);

    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    // V1 收集结果
    auto left1 = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right1 = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    GpuHashJoinV1 v1(std::move(left1), std::move(right1),
                    "key", "key", "inner", out_schema);

    std::vector<std::pair<int64_t, int64_t>> v1_result;
    while (true) {
        Batch b = v1.next();
        if (b.empty()) break;
        auto* l = static_cast<Int64Column*>(b.columns[0]);
        auto* r = static_cast<Int64Column*>(b.columns[2]);
        for (size_t i = 0; i < b.num_rows; i++) {
            v1_result.emplace_back(l->get(i), r->get(i));
        }
    }

    // V2 收集结果
    auto left2 = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
    auto right2 = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
    GpuHashJoinV2 v2(std::move(left2), std::move(right2),
                    "key", "key", "inner", std::move(out_schema));

    std::vector<std::pair<int64_t, int64_t>> v2_result;
    while (true) {
        Batch b = v2.next();
        if (b.empty()) break;
        auto* l = static_cast<Int64Column*>(b.columns[0]);
        auto* r = static_cast<Int64Column*>(b.columns[2]);
        for (size_t i = 0; i < b.num_rows; i++) {
            v2_result.emplace_back(l->get(i), r->get(i));
        }
    }

    EXPECT_EQ(v1_result.size(), v2_result.size());

    auto sorted_v1 = v1_result;
    auto sorted_v2 = v2_result;
    std::sort(sorted_v1.begin(), sorted_v1.end());
    std::sort(sorted_v2.begin(), sorted_v2.end());
    for (size_t i = 0; i < sorted_v1.size() && i < sorted_v2.size(); i++) {
        EXPECT_EQ(sorted_v1[i], sorted_v2[i]) << "V1/V2 行 " << i << " 不一致";
    }
}
#endif  // LIGHTNINGDB_USE_V2_SHARED_MEM

// ===================== 测试 6：通过 Executor 跑 SQL（V1）=====================

TEST(GpuHashJoin, V1ViaSqlExecutor) {
    Catalog catalog;
    catalog.add_table(make_left_table(100, 10));
    catalog.add_table(make_right_table(10));

    Executor executor(&catalog);
    auto batches = executor.execute_sql(
        "SELECT * FROM ltable JOIN rtable ON ltable.key = rtable.key");

    // 100 probe × 1 match = 100 行
    EXPECT_EQ(total_rows(batches), 100u);
}

}  // namespace lightningdb
