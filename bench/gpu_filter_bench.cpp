#include <benchmark/benchmark.h>
#include <memory>
#include <vector>
#include "executor/expr/expr.h"
#include "executor/filter/filter_operator.h"
#include "executor/filter/gpu_filter_operator.h"
#include "executor/scan/gpu_scan_operator.h"
#include "executor/scan/scan_operator.h"
#include "storage/table/table.h"

namespace lightningdb {

// 辅助：创建单列 INT64 表（id INT64），插入 n 行
static std::unique_ptr<Table> make_int64_table(int64_t n) {
    Schema schema({{"id", TypeId::INT64}});
    auto table = std::make_unique<Table>("t", std::move(schema));
    for (int64_t i = 0; i < n; i++) {
        Chunk* chunk = table->current_chunk();
        chunk->append_int64(0, i);
    }
    return table;
}

// 辅助：构造 id > n/2 谓词
static std::unique_ptr<Expr> make_id_gt_half(int64_t n) {
    auto e = std::make_unique<Expr>(Expr::BINARY_OP);
    e->str_val = ">";
    auto left = std::make_unique<Expr>(Expr::COLUMN_REF);
    left->name = "id";
    auto right = std::make_unique<Expr>(Expr::LITERAL_INT);
    right->int_val = n / 2;
    e->children.push_back(std::move(left));
    e->children.push_back(std::move(right));
    return e;
}

// CPU Filter benchmark：Scan + Filter (id > n/2)
static void BM_CpuFilter(benchmark::State& state) {
    int64_t n = state.range(0);
    auto table = make_int64_table(n);
    Schema schema = table->schema();

    for (auto _ : state) {
        auto scan = std::make_unique<ScanOperator>(table.get(), schema);
        auto pred = make_id_gt_half(n);
        FilterOperator filter(std::move(scan), std::move(pred), schema);

        size_t count = 0;
        while (true) {
            Batch b = filter.next();
            if (b.empty()) break;
            count += b.num_rows;
        }
        benchmark::DoNotOptimize(count);
    }
    state.SetItemsProcessed(state.iterations() * n);
    state.SetBytesProcessed(state.iterations() * n * sizeof(int64_t));
    state.SetLabel(std::to_string(n / 1'000'000) + "M rows");
}

// GPU Filter benchmark：GpuScan + GpuFilter (id > n/2)
// 包含 CPU→GPU 数据传输时间
static void BM_GpuFilter(benchmark::State& state) {
    int64_t n = state.range(0);
    auto table = make_int64_table(n);
    Schema schema = table->schema();

    for (auto _ : state) {
        auto scan = std::make_unique<GpuScanOperator>(table.get(), schema);
        auto pred = make_id_gt_half(n);
        GpuFilterOperator filter(std::move(scan), std::move(pred), schema);

        size_t count = 0;
        while (true) {
            Batch b = filter.next();
            if (b.empty()) break;
            count += b.num_rows;
        }
        benchmark::DoNotOptimize(count);
    }
    state.SetItemsProcessed(state.iterations() * n);
    state.SetBytesProcessed(state.iterations() * n * sizeof(int64_t));
    state.SetLabel(std::to_string(n / 1'000'000) + "M rows");
}

// 1M / 10M / 100M 行
BENCHMARK(BM_CpuFilter)->Arg(1000000)->Arg(10000000)->Arg(100000000)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_GpuFilter)->Arg(1000000)->Arg(10000000)->Arg(100000000)->Unit(benchmark::kMillisecond);

}  // namespace lightningdb

BENCHMARK_MAIN();
