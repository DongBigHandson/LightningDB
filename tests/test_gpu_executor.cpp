#include <gtest/gtest.h>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include "executor/filter/filter_operator.h"
#include "executor/filter/gpu_filter_operator.h"
#include "executor/pipeline/pipeline.h"
#include "executor/scan/gpu_scan_operator.h"
#include "executor/scan/scan_operator.h"
#include "executor/expr/expr.h"
#include "storage/catalog/catalog.h"
#include "storage/table/table.h"

namespace lightningdb {

// 辅助：创建 customer 表（id INT64, name STRING, age INT32）并插入 n 行
static std::unique_ptr<Table> make_customer_table(int n) {
    Schema schema({{"id", TypeId::INT64}, {"name", TypeId::STRING}, {"age", TypeId::INT32}});
    auto table = std::make_unique<Table>("customer", std::move(schema));
    for (int i = 0; i < n; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, i);
        chunk->append_string(1, "name_" + std::to_string(i));
        chunk->append_int32(2, 20 + i % 50);
    }
    return table;
}

// 辅助：统计所有 batch 的总行数
static size_t total_rows(const std::vector<Batch>& batches) {
    size_t n = 0;
    for (const auto& b : batches) n += b.num_rows;
    return n;
}

// ===================== GpuScanOperator 测试 =====================

// 基础正确性：100 行 GpuScan，验证数据经过 GPU round-trip 后无损
TEST(GpuExecutor, GpuScanBasic) {
    auto table = make_customer_table(100);
    GpuScanOperator scan(table.get(), table->schema());

    std::vector<Batch> batches;
    while (true) {
        Batch b = scan.next();
        if (b.empty()) break;
        batches.push_back(std::move(b));
    }

    ASSERT_EQ(batches.size(), 1u);
    EXPECT_EQ(batches[0].num_rows, 100u);
    EXPECT_EQ(batches[0].columns.size(), 3u);

    // 验证 id 列（INT64，经过 GPU round-trip）
    auto* id_col = static_cast<Int64Column*>(batches[0].columns[0]);
    EXPECT_EQ(id_col->get(0), 0);
    EXPECT_EQ(id_col->get(50), 50);
    EXPECT_EQ(id_col->get(99), 99);

    // 验证 name 列（STRING，直接引用未过 GPU）
    auto* name_col = static_cast<StringColumn*>(batches[0].columns[1]);
    EXPECT_EQ(name_col->get_value(0), "name_0");
    EXPECT_EQ(name_col->get_value(99), "name_99");

    // 验证 age 列（INT32，经过 GPU round-trip）
    auto* age_col = static_cast<Int32Column*>(batches[0].columns[2]);
    EXPECT_EQ(age_col->get(0), 20);
    EXPECT_EQ(age_col->get(99), 20 + 99 % 50);
}

// 100 万行 GpuScan，验证返回所有行
TEST(GpuExecutor, GpuScanOneMillionRows) {
    auto table = make_customer_table(1'000'000);
    GpuScanOperator scan(table.get(), table->schema());

    auto t_start = std::chrono::high_resolution_clock::now();
    size_t total = 0;
    while (true) {
        Batch b = scan.next();
        if (b.empty()) break;
        total += b.num_rows;
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    std::cout << "GpuScan 1M rows: " << ms << " ms" << std::endl;

    EXPECT_EQ(total, 1'000'000u);
}

// ===================== GpuFilterOperator 测试 =====================

// 辅助：构造 <col> <op> <literal> 谓词表达式
static std::unique_ptr<Expr> make_predicate(const std::string& col,
                                             const std::string& op,
                                             int64_t val) {
    auto e = std::make_unique<Expr>(Expr::BINARY_OP);
    e->str_val = op;
    auto left = std::make_unique<Expr>(Expr::COLUMN_REF);
    left->name = col;
    auto right = std::make_unique<Expr>(Expr::LITERAL_INT);
    right->int_val = val;
    e->children.push_back(std::move(left));
    e->children.push_back(std::move(right));
    return e;
}

// 基础正确性：1000 行 GpuFilter (id > 500)
TEST(GpuExecutor, GpuFilterBasic) {
    auto table = make_customer_table(1000);
    auto scan = std::make_unique<GpuScanOperator>(table.get(), table->schema());
    auto pred = make_predicate("id", ">", 500);

    Schema schema = table->schema();
    GpuFilterOperator filter(std::move(scan), std::move(pred), schema);

    std::vector<Batch> batches;
    while (true) {
        Batch b = filter.next();
        if (b.empty()) break;
        batches.push_back(std::move(b));
    }

    // id 0..999, id > 500 → id in [501, 999] = 499 行
    EXPECT_EQ(total_rows(batches), 499u);

    // 验证首行 id=501
    ASSERT_GE(batches.size(), 1u);
    auto* first_id = static_cast<Int64Column*>(batches[0].columns[0]);
    EXPECT_EQ(first_id->get(0), 501);

    // 验证所有返回的 id 都 > 500
    for (const auto& b : batches) {
        auto* id_col = static_cast<Int64Column*>(b.columns[0]);
        for (size_t i = 0; i < b.num_rows; i++) {
            EXPECT_GT(id_col->get(i), 500);
        }
    }
}

// 100 万行 GpuFilter: SELECT id FROM customer WHERE id > 500000 → 499999 行
TEST(GpuExecutor, GpuFilterOneMillionRows) {
    auto table = make_customer_table(1'000'000);
    auto scan = std::make_unique<GpuScanOperator>(table.get(), table->schema());
    auto pred = make_predicate("id", ">", 500000);

    Schema schema = table->schema();
    GpuFilterOperator filter(std::move(scan), std::move(pred), schema);

    auto t_start = std::chrono::high_resolution_clock::now();
    std::vector<Batch> batches;
    while (true) {
        Batch b = filter.next();
        if (b.empty()) break;
        batches.push_back(std::move(b));
    }
    auto t_end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    std::cout << "GpuFilter 1M rows (id > 500000): " << ms << " ms" << std::endl;

    // id 0..999999, id > 500000 → id in [500001, 999999] = 499999 行
    EXPECT_EQ(total_rows(batches), 499999u);

    // 验证首行 id=500001
    ASSERT_GE(batches.size(), 1u);
    auto* first_id = static_cast<Int64Column*>(batches[0].columns[0]);
    EXPECT_EQ(first_id->get(0), 500001);
}

// ===================== CPU vs GPU 结果一致性 =====================

TEST(GpuExecutor, CpuGpuResultConsistency) {
    auto table = make_customer_table(10000);

    // CPU 路径：ScanOperator + FilterOperator
    auto cpu_scan = std::make_unique<ScanOperator>(table.get(), table->schema());
    auto cpu_pred = make_predicate("age", ">", 30);
    Schema schema = table->schema();
    FilterOperator cpu_filter(std::move(cpu_scan), std::move(cpu_pred), schema);

    // GPU 路径：GpuScanOperator + GpuFilterOperator
    auto gpu_scan = std::make_unique<GpuScanOperator>(table.get(), table->schema());
    auto gpu_pred = make_predicate("age", ">", 30);
    GpuFilterOperator gpu_filter(std::move(gpu_scan), std::move(gpu_pred), schema);

    // 收集 CPU 结果
    std::vector<int32_t> cpu_ages;
    while (true) {
        Batch b = cpu_filter.next();
        if (b.empty()) break;
        auto* age_col = static_cast<Int32Column*>(b.columns[2]);
        for (size_t i = 0; i < b.num_rows; i++) {
            cpu_ages.push_back(age_col->get(i));
        }
    }

    // 收集 GPU 结果
    std::vector<int32_t> gpu_ages;
    while (true) {
        Batch b = gpu_filter.next();
        if (b.empty()) break;
        auto* age_col = static_cast<Int32Column*>(b.columns[2]);
        for (size_t i = 0; i < b.num_rows; i++) {
            gpu_ages.push_back(age_col->get(i));
        }
    }

    // 结果行数一致
    EXPECT_EQ(cpu_ages.size(), gpu_ages.size());

    // 逐行值一致
    for (size_t i = 0; i < cpu_ages.size() && i < gpu_ages.size(); i++) {
        EXPECT_EQ(cpu_ages[i], gpu_ages[i]) << "行 " << i << " 不一致";
    }

    // 所有 age 都应 > 30
    for (int32_t age : gpu_ages) {
        EXPECT_GT(age, 30);
    }
}

// 测试不同比较运算符
TEST(GpuExecutor, GpuFilterAllOperators) {
    auto table = make_customer_table(1000);

    struct TestCase {
        std::string op;
        int64_t val;
        size_t expected;  // 期望通过行数
    };

    // id 列 0..999
    std::vector<TestCase> cases = {
        {">",  500, 499},   // id > 500 → [501,999]
        {"<",  500, 500},   // id < 500 → [0,499]
        {">=", 500, 500},   // id >= 500 → [500,999]
        {"<=", 499, 500},   // id <= 499 → [0,499]
        {"=",  500, 1},     // id = 500 → {500}
        {"!=", 500, 999},   // id != 500 → [0,499]∪[501,999]
    };

    for (const auto& tc : cases) {
        auto scan = std::make_unique<GpuScanOperator>(table.get(), table->schema());
        auto pred = make_predicate("id", tc.op, tc.val);
        Schema schema = table->schema();
        GpuFilterOperator filter(std::move(scan), std::move(pred), schema);

        size_t count = 0;
        while (true) {
            Batch b = filter.next();
            if (b.empty()) break;
            count += b.num_rows;
        }
        EXPECT_EQ(count, tc.expected)
            << "operator " << tc.op << " " << tc.val << " failed";
    }
}

}  // namespace lightningdb
