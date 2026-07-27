// M7 GPU Hash Join Benchmark
//
// 对比 CPU / V1 / V2 在不同数据规模下的性能。
// 数据规模：left 1M/10M × right 1K/10K
//
// 注：V2 在大 build side（> 4K rows）下会 fallback 到 V1，性能 ≈ V1。
//     主要收益在小 build side（1K rows）场景。

#include <benchmark/benchmark.h>
#include <chrono>
#include <iostream>
#include <memory>
#include <vector>

#include "executor/join/gpu_hash_join_v1.h"
#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
#include "executor/join/gpu_hash_join_v2.h"
#endif
#include "executor/join/hash_join_operator.h"
#include "executor/scan/scan_operator.h"
#include "storage/table/table.h"

namespace lightningdb {

namespace {

// 创建 left 表：id INT64, key INT64 (key = id % mod)
static std::unique_ptr<Table> make_left_table(int64_t n, int mod) {
    Schema schema({{"id", TypeId::INT64}, {"key", TypeId::INT64}});
    auto table = std::make_unique<Table>("ltable", std::move(schema));
    for (int64_t i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_int64(1, i % mod);
    }
    return table;
}

// 创建 right 表：key INT64, val INT64
static std::unique_ptr<Table> make_right_table(int64_t n) {
    Schema schema({{"key", TypeId::INT64}, {"val", TypeId::INT64}});
    auto table = std::make_unique<Table>("rtable", std::move(schema));
    for (int64_t i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_int64(1, i * 10);
    }
    return table;
}

// 构造输出 schema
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

}  // namespace

// ===================== CPU Hash Join Benchmark =====================

static void BM_CpuHashJoin(benchmark::State& state) {
    int64_t left_n = state.range(0);
    int64_t right_n = state.range(1);

    auto left_table = make_left_table(left_n, static_cast<int>(right_n));
    auto right_table = make_right_table(right_n);
    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    for (auto _ : state) {
        auto left = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
        auto right = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
        HashJoinOperator join(std::move(left), std::move(right),
                              "key", "key", "inner", out_schema);

        size_t count = 0;
        while (true) {
            Batch b = join.next();
            if (b.empty()) break;
            count += b.num_rows;
        }
        benchmark::DoNotOptimize(count);
    }
    state.SetItemsProcessed(state.iterations() * left_n);
    state.SetLabel(std::to_string(left_n / 1000) + "K x " +
                   std::to_string(right_n) + " rows");
}

// ===================== V1 GPU Hash Join Benchmark =====================

static void BM_GpuHashJoinV1(benchmark::State& state) {
    int64_t left_n = state.range(0);
    int64_t right_n = state.range(1);

    auto left_table = make_left_table(left_n, static_cast<int>(right_n));
    auto right_table = make_right_table(right_n);
    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    for (auto _ : state) {
        auto left = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
        auto right = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
        GpuHashJoinV1 join(std::move(left), std::move(right),
                           "key", "key", "inner", out_schema);

        size_t count = 0;
        while (true) {
            Batch b = join.next();
            if (b.empty()) break;
            count += b.num_rows;
        }
        benchmark::DoNotOptimize(count);
    }
    state.SetItemsProcessed(state.iterations() * left_n);
    state.SetLabel(std::to_string(left_n / 1000) + "K x " +
                   std::to_string(right_n) + " rows");
}

// ===================== V2 GPU Hash Join Benchmark =====================

#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
static void BM_GpuHashJoinV2(benchmark::State& state) {
    int64_t left_n = state.range(0);
    int64_t right_n = state.range(1);

    auto left_table = make_left_table(left_n, static_cast<int>(right_n));
    auto right_table = make_right_table(right_n);
    Schema out_schema = make_join_schema(left_table->schema(), right_table->schema());

    for (auto _ : state) {
        auto left = std::make_unique<ScanOperator>(left_table.get(), left_table->schema());
        auto right = std::make_unique<ScanOperator>(right_table.get(), right_table->schema());
        GpuHashJoinV2 join(std::move(left), std::move(right),
                           "key", "key", "inner", out_schema);

        size_t count = 0;
        while (true) {
            Batch b = join.next();
            if (b.empty()) break;
            count += b.num_rows;
        }
        benchmark::DoNotOptimize(count);
    }
    state.SetItemsProcessed(state.iterations() * left_n);
    state.SetLabel(std::to_string(left_n / 1000) + "K x " +
                   std::to_string(right_n) + " rows");
}
#endif  // LIGHTNINGDB_USE_V2_SHARED_MEM

// ===================== 注册 Benchmark =====================

// 数据规模：1M×1K, 1M×10K, 10M×1K, 10M×10K
BENCHMARK(BM_CpuHashJoin)
    ->Args({1'000'000, 1'000})
    ->Args({1'000'000, 10'000})
    ->Args({10'000'000, 1'000})
    ->Args({10'000'000, 10'000})
    ->Unit(benchmark::kMillisecond)
    ->UseRealTime();

BENCHMARK(BM_GpuHashJoinV1)
    ->Args({1'000'000, 1'000})
    ->Args({1'000'000, 10'000})
    ->Args({10'000'000, 1'000})
    ->Args({10'000'000, 10'000})
    ->Unit(benchmark::kMillisecond)
    ->UseRealTime();

#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
BENCHMARK(BM_GpuHashJoinV2)
    ->Args({1'000'000, 1'000})
    ->Args({1'000'000, 10'000})
    ->Args({10'000'000, 1'000})
    ->Args({10'000'000, 10'000})
    ->Unit(benchmark::kMillisecond)
    ->UseRealTime();
#endif

}  // namespace lightningdb

BENCHMARK_MAIN();
