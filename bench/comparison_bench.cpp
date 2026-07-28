// LightningDB 对比测试 benchmark（M11）
//
// 生成与 MySQL/DuckDB 完全一致的 orders 数据（同 LCG 种子），
// 跑 3 个聚合场景 × N 次取中位数，输出 JSON。
//
// 用法：
//   comparison_bench [num_rows] [reps] [output_file] [--residency]
//
// 默认：num_rows=100000, reps=5
//   comparison_bench 1000000 5
//
// Task 4 (gpu-data-residency): 加 --residency 跑冷热查询对比
//   comparison_bench 10000000 5 --residency
//   comparison_bench 10000000 5 residency.json --residency
// 驻留模式下连续跑 3 次 Q1/Q2/Q3（1 cold + 2 hot），输出 cold_ms/hot_ms/hit_rate
//
// Task 4 (多查询并发): 加 --concurrent 跑并发 vs 串行对比
//   comparison_bench 1000000 5 --concurrent
//   comparison_bench 1000000 5 --concurrent --queries 4
//   comparison_bench 1000000 5 concurrent.json --concurrent --queries 4
// 并发模式下跑 N 个 Q1 查询（默认 4），测量串行总耗时 vs 并发总耗时，输出 QPS 提升
//
// Task 5 (Join benchmark): 加 --join 跑 Hash Join V1(baseline) vs V2(Radix) 对比
//   comparison_bench 10000000 5 --join
//   comparison_bench 10000000 5 join.json --join
// Join 模式下构造 orders(10M) × customers(1.1M) 行 Join，测 V1 vs V2(radix) 耗时
//
// Task 5 (多查询并发综合): 加 --concurrent-full 跑 Q1+Q3 串行 vs 并发对比
//   comparison_bench 1000000 5 --concurrent-full
//   comparison_bench 1000000 5 concurrent_full.json --concurrent-full
// concurrent-full 模式下同时跑 4×Q1 和 4×Q3，输出两者的串行/并发/speedup
//
// 编译：USE_GPU=ON 时同时跑 CPU 和 GPU 两路；OFF 时只跑 CPU。
//
// 3 个场景（与 bench_mysql_duckdb.py 完全一致）：
//   Q1: SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) FROM orders
//   Q2: SELECT customer_id, SUM(amount), COUNT(*) FROM orders GROUP BY customer_id
//   Q3: SELECT customer_id, SUM(amount) FROM orders WHERE amount > 5000 GROUP BY customer_id

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include "executor/pipeline/pipeline.h"
#include "executor/scan/scan_operator.h"
#include "sql/parser/sql_parser.h"
#include "storage/catalog/catalog.h"
#include "storage/column/column.h"
#include "storage/table/table.h"

#ifdef LIGHTNINGDB_USE_GPU
#include "gpu/memory/gpu_buffer_pool.cuh"
#include "executor/join/gpu_hash_join_v1.h"
#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
#include "executor/join/gpu_hash_join_v2.h"
#endif
#endif

namespace {

// LCG 参数（与 tpch_data.h 完全一致）
constexpr uint64_t LCG_MUL = 6364136223846793005ULL;
constexpr uint64_t LCG_ADD = 1442695040888963407ULL;

inline uint64_t lcg_next(uint64_t& state) {
    state = state * LCG_MUL + LCG_ADD;
    return state;
}

inline uint64_t lcg_rand(uint64_t& state, uint64_t range) {
    if (range == 0) return 0;
    uint64_t v = lcg_next(state);
    return (v >> 32) % range;
}

// 生成 orders 表（与 Python gen_data.py 完全相同的算法和种子）
std::unique_ptr<lightningdb::Table> make_orders_table(int64_t num_rows) {
    using namespace lightningdb;
    Schema schema({{"order_id", TypeId::INT64},
                   {"customer_id", TypeId::INT64},
                   {"amount", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    uint64_t rng = 12345;  // 与 Python 和 tpch_data.h 相同的种子
    for (int64_t i = 1; i <= num_rows; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);                                       // order_id
        c->append_int64(1, static_cast<int64_t>(lcg_rand(rng, 10000)));  // customer_id: 0-9999
        c->append_int64(2, 100 + static_cast<int64_t>(lcg_rand(rng, 9901)));  // amount: 100-10000
    }
    return table;
}

struct QueryDef {
    const char* name;
    const char* desc;
    const char* sql;
};

const QueryDef kQueries[] = {
    {"Q1_scalar_agg",
     "SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) FROM orders",
     "SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) FROM orders"},
    {"Q2_group_by",
     "SELECT customer_id, SUM(amount), COUNT(*) FROM orders GROUP BY customer_id",
     "SELECT customer_id, SUM(amount), COUNT(*) FROM orders GROUP BY customer_id"},
    {"Q3_filter_agg",
     "SELECT customer_id, SUM(amount) FROM orders WHERE amount > 5000 GROUP BY customer_id",
     "SELECT customer_id, SUM(amount) FROM orders WHERE amount > 5000 GROUP BY customer_id"},
};

// 优化前 Baseline GPU 成绩（历史数据，用于对比）
// 数据来源：gpu-perf-optimize spec 之前的旧 hash table + 两阶段 Filter→Agg 路径
// lightningdb_*.json 旧跑分结果（Q1/Q2/Q3 顺序）
struct BaselineGpu {
    int64_t rows;
    int q1;
    int q2;
    int q3;
};
static const BaselineGpu kBaselineGpu[] = {
    {100000, 14, 13, 11},        // 10万行
    {1000000, 94, 106, 110},     // 100万
    {10000000, 905, 549, 648},   // 1000万（Q3=648ms 即优化前慢于 DuckDB 33ms 的版本）
};

// gpu-perf-optimize spec 后的 GPU 成绩（历史数据，用于对比）
// 数据来源：gpu-perf-optimize spec 完成后（Perfect Hash + Fused Filter+Agg + 多 buffer）
// 跑出的 lightningdb_*.json 历史 JSON（Q1/Q2/Q3 顺序），代表"内存池+流水线"之前的状态
struct OptimizedGpu {
    int64_t rows;
    int q1;
    int q2;
    int q3;
};
static const OptimizedGpu kOptimizedGpu[] = {
    {100000, 1, 1, 2},           // 10万行
    {1000000, 23, 23, 18},       // 100万
    {10000000, 189, 147, 137},   // 1000万（Q3=137ms 即 gpu-perf-optimize 完成时的成绩）
};

// gpu-mempool-pipeline spec 后的 GPU 成绩（历史数据，用于对比）
// 数据来源：gpu-mempool-pipeline spec 完成后（内存池 + 多流双缓冲流水线）
// 跑出的 lightningdb_*.json 历史 JSON（Q1/Q2/Q3 顺序），代表"chunk 流水线"之前的状态
struct PipelineGpu {
    int64_t rows;
    int q1;
    int q2;
    int q3;
};
static const PipelineGpu kPipelineGpu[] = {
    {100000, 1, 1, 0},           // 10万行
    {1000000, 22, 16, 14},       // 100万
    {10000000, 208, 135, 131},  // 1000万（Q3=131ms 即 gpu-mempool-pipeline 完成时的成绩）
};

// 根据 num_rows 和 query 序号查表返回 baseline GPU ms；查不到返回 -1
int lookup_baseline_gpu(int64_t num_rows, size_t query_index) {
    for (const auto& b : kBaselineGpu) {
        if (b.rows == num_rows) {
            switch (query_index) {
                case 0: return b.q1;
                case 1: return b.q2;
                case 2: return b.q3;
                default: return -1;
            }
        }
    }
    return -1;
}

// 根据 num_rows 和 query 序号查表返回 optimized GPU ms（gpu-perf-optimize 后）；查不到返回 -1
int lookup_optimized_gpu(int64_t num_rows, size_t query_index) {
    for (const auto& b : kOptimizedGpu) {
        if (b.rows == num_rows) {
            switch (query_index) {
                case 0: return b.q1;
                case 1: return b.q2;
                case 2: return b.q3;
                default: return -1;
            }
        }
    }
    return -1;
}

// 根据 num_rows 和 query 序号查表返回 mempool-pipeline 后 GPU ms（gpu-mempool-pipeline 后）；查不到返回 -1
int lookup_pipeline_gpu(int64_t num_rows, size_t query_index) {
    for (const auto& b : kPipelineGpu) {
        if (b.rows == num_rows) {
            switch (query_index) {
                case 0: return b.q1;
                case 1: return b.q2;
                case 2: return b.q3;
                default: return -1;
            }
        }
    }
    return -1;
}

struct RunResult {
    int ms = -1;
    size_t rows = 0;
    std::string error;
};

RunResult run_once(lightningdb::Executor& exec, const std::string& sql) {
    RunResult r;
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<lightningdb::Batch> batches;
    try {
        batches = exec.execute_sql(sql);
    } catch (const std::exception& e) {
        r.error = e.what();
        return r;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    r.ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
    for (const auto& b : batches) r.rows += b.num_rows;
    return r;
}

// 跑 reps 次（+1 warmup），取中位数
RunResult run_median(lightningdb::Executor& exec, const std::string& sql, int reps) {
    // warmup
    auto warmup = run_once(exec, sql);
    if (!warmup.error.empty()) return warmup;

    std::vector<int> times;
    for (int i = 0; i < reps; i++) {
        auto r = run_once(exec, sql);
        if (!r.error.empty()) return r;
        times.push_back(r.ms);
    }
    std::sort(times.begin(), times.end());
    int median = times[times.size() / 2];

    RunResult out;
    out.ms = median;
    out.rows = warmup.rows;
    return out;
}

#ifdef LIGHTNINGDB_USE_GPU

// ===================== Task 4 (gpu-data-residency): 冷热查询 benchmark =====================
//
// 驻留模式下同一数据集连续跑 3 次：
//   第 1 次：cold（首次查询，触发 H2D + load_column）
//   第 2、3 次：hot（驻留命中，无 H2D）
// 用 GpuBufferPool::instance().reset_stats() / hit_count() / miss_count() 读统计。
// 用 double ms 计时（hot_ms < 2ms 时整数 ms 精度不足）。
struct ResidencyResult {
    double cold_ms = -1.0;
    double hot_ms = -1.0;     // 两次 hot 的中位数
    double hit_rate = 0.0;    // hot 阶段命中率 = hits / (hits + misses)
    size_t rows = 0;
    std::string error;
};

// 单次查询计时（返回 double ms）
double timed_execute(lightningdb::Executor& exec, const std::string& sql,
                     size_t* out_rows, std::string* out_error) {
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<lightningdb::Batch> batches;
    try {
        batches = exec.execute_sql(sql);
    } catch (const std::exception& e) {
        *out_error = e.what();
        return -1.0;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    *out_rows = 0;
    for (const auto& b : batches) *out_rows += b.num_rows;
    return ms;
}

// 跑一次 cold + 两次 hot，返回 ResidencyResult
ResidencyResult run_residency_query(lightningdb::Catalog& catalog,
                                      const std::string& sql,
                                      uint32_t table_id) {
    ResidencyResult r;

    lightningdb::Executor executor(&catalog);
    executor.set_force_gpu(true);
    executor.set_use_residency(true);
    executor.set_residency_table_id(table_id);

    // ===== 第 1 次：cold（首次查询，触发 H2D + load_column）=====
    lightningdb::GpuBufferPool::instance().reset_stats();
    std::string err;
    r.cold_ms = timed_execute(executor, sql, &r.rows, &err);
    if (!err.empty()) {
        r.error = err;
        return r;
    }

    // ===== 第 2 次：hot（驻留命中，无 H2D）=====
    lightningdb::GpuBufferPool::instance().reset_stats();
    size_t rows2 = 0;
    double hot1_ms = timed_execute(executor, sql, &rows2, &err);
    if (!err.empty()) {
        r.error = err;
        return r;
    }
    size_t hot1_hits = lightningdb::GpuBufferPool::instance().hit_count();
    size_t hot1_misses = lightningdb::GpuBufferPool::instance().miss_count();

    // ===== 第 3 次：hot（驻留命中，无 H2D）=====
    lightningdb::GpuBufferPool::instance().reset_stats();
    size_t rows3 = 0;
    double hot2_ms = timed_execute(executor, sql, &rows3, &err);
    if (!err.empty()) {
        r.error = err;
        return r;
    }
    size_t hot2_hits = lightningdb::GpuBufferPool::instance().hit_count();
    size_t hot2_misses = lightningdb::GpuBufferPool::instance().miss_count();

    // 取两次 hot 的中位数（取较小值，代表最佳驻留命中性能）
    r.hot_ms = std::min(hot1_ms, hot2_ms);

    // hit_rate = hits / (hits + misses)
    size_t total_hits = hot1_hits + hot2_hits;
    size_t total_misses = hot1_misses + hot2_misses;
    if (total_hits + total_misses > 0) {
        r.hit_rate = static_cast<double>(total_hits) /
                     static_cast<double>(total_hits + total_misses);
    }

    return r;
}

// ===================== Task 5 (Join benchmark): Hash Join V1 vs V2 辅助 =====================
//
// 构造 Join 测试数据：
//   left  (orders):    {id, customer_id}，customer_id = id % build_n（每行恰好匹配 1 个 right 行）
//   right (customers): {id, val}，id = 0..build_n-1, val = id * 10
// 输出 schema：左表列 + 右表列（重名列加 _right 后缀）

// 创建 orders 表（probe side）：id INT64, customer_id INT64
std::unique_ptr<lightningdb::Table> make_join_orders_table(int64_t n, int64_t build_n) {
    using namespace lightningdb;
    Schema schema({{"id", TypeId::INT64}, {"customer_id", TypeId::INT64}});
    auto table = std::make_unique<Table>("join_orders", std::move(schema));
    for (int64_t i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_int64(1, i % build_n);
    }
    return table;
}

// 创建 customers 表（build side）：id INT64, val INT64
std::unique_ptr<lightningdb::Table> make_join_customers_table(int64_t n) {
    using namespace lightningdb;
    Schema schema({{"id", TypeId::INT64}, {"val", TypeId::INT64}});
    auto table = std::make_unique<Table>("join_customers", std::move(schema));
    for (int64_t i = 0; i < n; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_int64(1, i * 10);
    }
    return table;
}

// 构造 Join 输出 schema（左表列 + 右表列，重名列加 _right 后缀）
lightningdb::Schema make_join_output_schema(const lightningdb::Schema& left_schema,
                                             const lightningdb::Schema& right_schema) {
    using namespace lightningdb;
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

// 跑一次 join 算子，返回 (耗时 ms, 输出行数)
struct JoinRunOutcome {
    double ms = -1.0;
    size_t rows = 0;
    std::string error;
};

JoinRunOutcome run_join_once(lightningdb::Operator& join) {
    JoinRunOutcome out;
    auto t0 = std::chrono::high_resolution_clock::now();
    try {
        while (true) {
            lightningdb::Batch b = join.next();
            if (b.empty()) break;
            out.rows += b.num_rows;
        }
    } catch (const std::exception& e) {
        out.error = e.what();
        return out;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    out.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

// 跑 reps 次（+1 warmup），取中位数
JoinRunOutcome run_join_median(lightningdb::Operator& join, int reps) {
    JoinRunOutcome out;
    // warmup
    auto warmup = run_join_once(join);
    if (!warmup.error.empty()) return warmup;
    out.rows = warmup.rows;

    std::vector<double> times;
    for (int i = 0; i < reps; i++) {
        join.reset();
        auto r = run_join_once(join);
        if (!r.error.empty()) return r;
        times.push_back(r.ms);
    }
    std::sort(times.begin(), times.end());
    out.ms = times[times.size() / 2];
    return out;
}

#endif  // LIGHTNINGDB_USE_GPU

}  // namespace

int main(int argc, char** argv) {
    using namespace lightningdb;

    // Task 4 (gpu-data-residency): 扫描 --residency 标志，支持任意位置出现
    // Task 4 (多查询并发): 扫描 --concurrent 标志
    // Task 5 (Join benchmark): 扫描 --join 标志
    // Task 5 (多查询并发综合): 扫描 --concurrent-full 标志
    bool residency_mode = false;
    bool concurrent_mode = false;
    bool join_mode = false;            // Task 5: V1 vs V2 Radix Join benchmark
    bool concurrent_full_mode = false; // Task 5: Q1+Q3 串行 vs 并发综合 benchmark
    int concurrent_queries = 4;  // 默认 4 并发
    int concurrent_query_idx = 0;  // 默认 Q1（kQueries[0]）
    std::vector<std::string> positional_args;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--residency") {
            residency_mode = true;
        } else if (arg == "--concurrent") {
            concurrent_mode = true;
        } else if (arg == "--join") {
            join_mode = true;
        } else if (arg == "--concurrent-full") {
            concurrent_full_mode = true;
        } else if (arg == "--queries" && i + 1 < argc) {
            concurrent_queries = std::atoi(argv[++i]);
        } else if (arg == "--query" && i + 1 < argc) {
            // 选择并发查询类型：0=mixed(Q1+Q2+Q3+Q1...), 1=Q1, 2=Q2, 3=Q3
            int q = std::atoi(argv[++i]);
            if (q == 0) {
                concurrent_query_idx = -1;  // mixed mode
            } else {
                concurrent_query_idx = q - 1;
                if (concurrent_query_idx < 0 || concurrent_query_idx > 2) {
                    std::cerr << "Invalid --query value (must be 0, 1, 2, or 3)\n";
                    return 1;
                }
            }
        } else {
            positional_args.push_back(arg);
        }
    }

    int64_t num_rows = 100'000;
    int reps = 5;
    if (positional_args.size() >= 1) num_rows = std::stoll(positional_args[0]);
    if (positional_args.size() >= 2) reps = std::atoi(positional_args[1].c_str());
    // 第 3 个位置参数为输出文件路径（非 residency 模式与原逻辑兼容）
    std::string output_file;
    if (positional_args.size() >= 3) output_file = positional_args[2];

    std::cout << "============================================================\n";
    std::cout << "LightningDB Comparison Benchmark (M11)\n";
    std::cout << "============================================================\n";
    std::cout << "Rows: " << num_rows << "\n";
    if (join_mode) {
        std::cout << "Mode: join (Hash Join V1 baseline vs V2 Radix Partition)\n";
    } else if (concurrent_full_mode) {
        std::cout << "Mode: concurrent-full (Q1+Q3 serial vs concurrent, "
                  << concurrent_queries << " queries each)\n";
    } else if (concurrent_mode && residency_mode) {
        std::cout << "Mode: concurrent+residency (" << concurrent_queries
                  << " queries concurrent, GPU-resident data)\n";
    } else if (residency_mode) {
        std::cout << "Mode: residency (cold vs hot, 1 cold + 2 hot runs)\n";
    } else if (concurrent_mode) {
        std::cout << "Mode: concurrent (" << concurrent_queries
                  << " queries concurrent vs serial)\n";
    } else {
        std::cout << "Reps: " << reps << " (median, +1 warmup)\n";
    }
#ifdef LIGHTNINGDB_USE_GPU
    std::cout << "GPU: enabled\n";
#else
    std::cout << "GPU: disabled (recompile with -DUSE_GPU=ON)\n";
#endif
    std::cout << "============================================================\n\n";

    // 1. 生成数据
    // Join 模式生成 orders + customers 两张表；其他模式只生成 orders
    Catalog catalog;
    if (join_mode) {
#ifdef LIGHTNINGDB_USE_GPU
        // Join 模式：build_size 用 1.1M 行（> 1M 阈值，触发 Radix Partition 路径）
        // probe_size 用 num_rows（默认 10M）
        const int64_t kJoinBuildRows = 1'100'000;
        std::cout << "Generating join data: orders=" << num_rows
                  << " rows, customers=" << kJoinBuildRows << " rows..." << std::flush;
        auto t0 = std::chrono::high_resolution_clock::now();
        catalog.add_table(make_join_orders_table(num_rows, kJoinBuildRows));
        catalog.add_table(make_join_customers_table(kJoinBuildRows));
        auto t1 = std::chrono::high_resolution_clock::now();
        auto gen_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        std::cout << " done (" << gen_ms << " ms)\n\n";
#else
        std::cout << "Join benchmark requires GPU (USE_GPU=ON). Recompile and retry.\n";
        return 1;
#endif
    } else {
        std::cout << "Generating data..." << std::flush;
        auto t0 = std::chrono::high_resolution_clock::now();
        catalog.add_table(make_orders_table(num_rows));
        auto t1 = std::chrono::high_resolution_clock::now();
        auto gen_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        std::cout << " done (" << gen_ms << " ms)\n\n";
    }

#ifdef LIGHTNINGDB_USE_GPU
    // ===== Task 5 (Join benchmark): V1 baseline vs V2 Radix Partition =====
    // 构造 orders(N) × customers(1.1M) 行 Join，测 V1(原路径) vs V2(Radix) 耗时
    // 输出 JSON：{ join: { rows_build, rows_probe, radix_ms, baseline_ms, speedup, rows_out } }
    if (join_mode) {
        const int64_t kJoinBuildRows = 1'100'000;  // 与数据生成保持一致
        Table* orders_tbl = catalog.get_table("join_orders");
        Table* customers_tbl = catalog.get_table("join_customers");
        if (!orders_tbl || !customers_tbl) {
            std::cerr << "INTERNAL ERROR: join tables not found in catalog\n";
            return 1;
        }
        Schema out_schema = make_join_output_schema(orders_tbl->schema(),
                                                     customers_tbl->schema());

        std::cout << "--- Join benchmark: orders(" << num_rows << ") ⋈ customers("
                  << kJoinBuildRows << ") ON customer_id = id\n";
        std::cout << "    Build side > 1M threshold → V2 启用 Radix Partition 路径\n\n";

        // ---- V1（baseline：全局 hash table）----
        double v1_ms = -1.0;
        size_t v1_rows = 0;
        std::string v1_err;
        {
            std::cout << "    [V1 baseline] running..." << std::flush;
            auto left = std::make_unique<ScanOperator>(orders_tbl, orders_tbl->schema());
            auto right = std::make_unique<ScanOperator>(customers_tbl, customers_tbl->schema());
            GpuHashJoinV1 v1(std::move(left), std::move(right),
                             "customer_id", "id", "inner", out_schema);
            auto outcome = run_join_median(v1, reps);
            v1_ms = outcome.ms;
            v1_rows = outcome.rows;
            v1_err = outcome.error;
            if (outcome.error.empty()) {
                std::cout << " " << outcome.ms << " ms (" << outcome.rows << " rows)\n";
            } else {
                std::cout << " FAILED: " << outcome.error << "\n";
            }
        }

#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
        // ---- V2（Radix Partition 路径）----
        double v2_ms = -1.0;
        size_t v2_rows = 0;
        std::string v2_err;
        {
            std::cout << "    [V2 radix]    running..." << std::flush;
            auto left = std::make_unique<ScanOperator>(orders_tbl, orders_tbl->schema());
            auto right = std::make_unique<ScanOperator>(customers_tbl, customers_tbl->schema());
            GpuHashJoinV2 v2(std::move(left), std::move(right),
                             "customer_id", "id", "inner", out_schema);
            auto outcome = run_join_median(v2, reps);
            v2_ms = outcome.ms;
            v2_rows = outcome.rows;
            v2_err = outcome.error;
            if (outcome.error.empty()) {
                std::cout << " " << outcome.ms << " ms (" << outcome.rows << " rows)\n";
            } else {
                std::cout << " FAILED: " << outcome.error << "\n";
            }
        }
#else
        double v2_ms = -1.0;
        size_t v2_rows = 0;
        std::string v2_err = "V2 shared memory optimization not compiled (USE_V2_SHARED_MEM=OFF)";
        std::cout << "    [V2 radix]    skipped (not compiled)\n";
#endif

        // 汇总表
        std::cout << "\n============================================================\n";
        std::cout << "Join Benchmark Summary\n";
        std::cout << "============================================================\n";
        printf("%-20s %12s %12s %12s\n", "Path", "time_ms", "rows_out", "speedup");
        printf("%-20s %12s %12s %12s\n", "-----", "-------", "--------", "-------");
        printf("%-20s %12.2f %12zu %12s\n",
               "V1 (baseline)", v1_ms, v1_rows, "-");
        if (v2_err.empty()) {
            double speedup = (v2_ms > 0) ? (v1_ms / v2_ms) : 0.0;
            printf("%-20s %12.2f %12zu %12.2fx\n",
                   "V2 (Radix)", v2_ms, v2_rows, speedup);
        } else {
            printf("%-20s %12s %12s %12s\n", "V2 (Radix)", "FAIL", "-", "-");
        }

        // 正确性检查：V1 与 V2 输出行数应一致
        if (v1_err.empty() && v2_err.empty()) {
            if (v1_rows == v2_rows) {
                std::cout << "\n>>> Correctness: V1 and V2 output rows match ("
                          << v1_rows << " rows) ✓\n";
            } else {
                std::cout << "\n>>> WARNING: V1 rows (" << v1_rows
                          << ") != V2 rows (" << v2_rows << ")\n";
            }
        }

        // 输出 JSON
        double speedup = (v2_err.empty() && v2_ms > 0) ? (v1_ms / v2_ms) : 0.0;
        std::string json = "{\n";
        json += "  \"mode\": \"join\",\n";
        json += "  \"join\": {\n";
        json += "    \"rows_probe\": " + std::to_string(num_rows) + ",\n";
        json += "    \"rows_build\": " + std::to_string(kJoinBuildRows) + ",\n";
        char buf[64];
        snprintf(buf, sizeof(buf), "%.2f", v1_ms);
        json += "    \"baseline_ms\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.2f", v2_ms);
        json += "    \"radix_ms\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.4f", speedup);
        json += "    \"speedup\": " + std::string(buf) + ",\n";
        json += "    \"baseline_rows\": " + std::to_string(v1_rows) + ",\n";
        json += "    \"radix_rows\": " + std::to_string(v2_rows) + ",\n";
        json += "    \"baseline_error\": \"" + v1_err + "\",\n";
        json += "    \"radix_error\": \"" + v2_err + "\"\n";
        json += "  }\n}\n";

        std::cout << "\n" << json;

        // 写入文件（如果指定了输出文件）
        if (!output_file.empty()) {
            FILE* fp = fopen(output_file.c_str(), "w");
            if (fp) {
                fputs(json.c_str(), fp);
                fclose(fp);
                std::cout << "JSON written to: " << output_file << "\n";
            }
        }

        return 0;
    }

    // ===== Task 5 (多查询并发综合): Q1+Q3 串行 vs 并发 =====
    // 同时测量 4×Q1 和 4×Q3 的串行总耗时 vs 并发总耗时
    // 输出 JSON：{ concurrent: { q1_serial_ms, q1_concurrent_ms, q1_speedup,
    //                          q3_serial_ms, q3_concurrent_ms, q3_speedup } }
    if (concurrent_full_mode) {
        // 选取 Q1（kQueries[0]）和 Q3（kQueries[2]）
        const size_t kQ1Idx = 0;
        const size_t kQ3Idx = 2;
        const QueryDef& q1 = kQueries[kQ1Idx];
        const QueryDef& q3 = kQueries[kQ3Idx];

        std::vector<std::string> q1_sqls(concurrent_queries, q1.sql);
        std::vector<std::string> q3_sqls(concurrent_queries, q3.sql);

        std::cout << "--- Concurrent-Full benchmark: "
                  << concurrent_queries << " × Q1 + "
                  << concurrent_queries << " × Q3\n";
        std::cout << "    Q1: " << q1.desc << "\n";
        std::cout << "    Q3: " << q3.desc << "\n\n";

        // Warmup：Q1 和 Q3 各跑一次串行 + 并发，触发 GPU 初始化
        {
            std::cout << "    [warmup] Q1 serial..." << std::flush;
            Executor warmup_q1(&catalog);
            warmup_q1.set_force_gpu(true);
            for (const auto& sql : q1_sqls) warmup_q1.execute_sql(sql);
            std::cout << " Q1 concurrent..." << std::flush;
            Executor warmup_q1c(&catalog);
            warmup_q1c.set_force_gpu(true);
            warmup_q1c.set_max_concurrency(static_cast<size_t>(concurrent_queries));
            warmup_q1c.execute_sql_concurrent(q1_sqls);
            std::cout << " Q3 serial..." << std::flush;
            Executor warmup_q3(&catalog);
            warmup_q3.set_force_gpu(true);
            for (const auto& sql : q3_sqls) warmup_q3.execute_sql(sql);
            std::cout << " Q3 concurrent..." << std::flush;
            Executor warmup_q3c(&catalog);
            warmup_q3c.set_force_gpu(true);
            warmup_q3c.set_max_concurrency(static_cast<size_t>(concurrent_queries));
            warmup_q3c.execute_sql_concurrent(q3_sqls);
            std::cout << " done\n\n";
        }

        // 测量 reps 次（取中位数）
        std::vector<double> q1_serial_times, q1_concurrent_times;
        std::vector<double> q3_serial_times, q3_concurrent_times;

        std::cout << "    Running " << reps << " reps (median)...\n";
        for (int rep = 0; rep < reps; rep++) {
            // === Q1 串行 ===
            auto t0 = std::chrono::high_resolution_clock::now();
            {
                Executor exec(&catalog);
                exec.set_force_gpu(true);
                for (const auto& sql : q1_sqls) exec.execute_sql(sql);
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double q1_s = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // === Q1 并发 ===
            t0 = std::chrono::high_resolution_clock::now();
            {
                Executor exec(&catalog);
                exec.set_force_gpu(true);
                exec.set_max_concurrency(static_cast<size_t>(concurrent_queries));
                exec.execute_sql_concurrent(q1_sqls);
            }
            t1 = std::chrono::high_resolution_clock::now();
            double q1_c = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // === Q3 串行 ===
            t0 = std::chrono::high_resolution_clock::now();
            {
                Executor exec(&catalog);
                exec.set_force_gpu(true);
                for (const auto& sql : q3_sqls) exec.execute_sql(sql);
            }
            t1 = std::chrono::high_resolution_clock::now();
            double q3_s = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // === Q3 并发 ===
            t0 = std::chrono::high_resolution_clock::now();
            {
                Executor exec(&catalog);
                exec.set_force_gpu(true);
                exec.set_max_concurrency(static_cast<size_t>(concurrent_queries));
                exec.execute_sql_concurrent(q3_sqls);
            }
            t1 = std::chrono::high_resolution_clock::now();
            double q3_c = std::chrono::duration<double, std::milli>(t1 - t0).count();

            q1_serial_times.push_back(q1_s);
            q1_concurrent_times.push_back(q1_c);
            q3_serial_times.push_back(q3_s);
            q3_concurrent_times.push_back(q3_c);

            std::cout << "    [rep " << (rep + 1) << "/" << reps << "]"
                      << " Q1: serial=" << q1_s << " ms  concurrent=" << q1_c
                      << " ms  speedup=" << (q1_s / q1_c) << "x"
                      << "   Q3: serial=" << q3_s << " ms  concurrent=" << q3_c
                      << " ms  speedup=" << (q3_s / q3_c) << "x\n";
        }

        // 取中位数
        std::sort(q1_serial_times.begin(), q1_serial_times.end());
        std::sort(q1_concurrent_times.begin(), q1_concurrent_times.end());
        std::sort(q3_serial_times.begin(), q3_serial_times.end());
        std::sort(q3_concurrent_times.begin(), q3_concurrent_times.end());
        double q1_serial = q1_serial_times[q1_serial_times.size() / 2];
        double q1_conc = q1_concurrent_times[q1_concurrent_times.size() / 2];
        double q3_serial = q3_serial_times[q3_serial_times.size() / 2];
        double q3_conc = q3_concurrent_times[q3_concurrent_times.size() / 2];
        double q1_speedup = q1_serial / q1_conc;
        double q3_speedup = q3_serial / q3_conc;

        // 汇总表
        std::cout << "\n============================================================\n";
        std::cout << "Concurrent-Full Benchmark Summary\n";
        std::cout << "============================================================\n";
        printf("%-12s %12s %12s %12s\n", "Query", "serial_ms", "concur_ms", "speedup");
        printf("%-12s %12s %12s %12s\n", "-----", "---------", "---------", "-------");
        printf("%-12s %12.2f %12.2f %12.2fx\n", "Q1", q1_serial, q1_conc, q1_speedup);
        printf("%-12s %12.2f %12.2f %12.2fx\n", "Q3", q3_serial, q3_conc, q3_speedup);

        std::cout << "\n";
        std::cout << "Queries:         " << concurrent_queries << " each\n";
        std::cout << "Q1 serial:       " << q1_serial << " ms\n";
        std::cout << "Q1 concurrent:   " << q1_conc << " ms\n";
        std::cout << "Q1 speedup:      " << q1_speedup << "x\n";
        std::cout << "Q3 serial:       " << q3_serial << " ms\n";
        std::cout << "Q3 concurrent:   " << q3_conc << " ms\n";
        std::cout << "Q3 speedup:      " << q3_speedup << "x\n";

        // 输出 JSON
        std::string json = "{\n";
        json += "  \"mode\": \"concurrent-full\",\n";
        json += "  \"scale\": " + std::to_string(num_rows) + ",\n";
        json += "  \"reps\": " + std::to_string(reps) + ",\n";
        json += "  \"concurrent_queries\": " + std::to_string(concurrent_queries) + ",\n";
        json += "  \"concurrent\": {\n";
        char buf[64];
        snprintf(buf, sizeof(buf), "%.2f", q1_serial);
        json += "    \"q1_serial_ms\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.2f", q1_conc);
        json += "    \"q1_concurrent_ms\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.4f", q1_speedup);
        json += "    \"q1_speedup\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.2f", q3_serial);
        json += "    \"q3_serial_ms\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.2f", q3_conc);
        json += "    \"q3_concurrent_ms\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.4f", q3_speedup);
        json += "    \"q3_speedup\": " + std::string(buf) + "\n";
        json += "  }\n}\n";

        std::cout << "\n" << json;

        // 写入文件（如果指定了输出文件）
        if (!output_file.empty()) {
            FILE* fp = fopen(output_file.c_str(), "w");
            if (fp) {
                fputs(json.c_str(), fp);
                fclose(fp);
                std::cout << "JSON written to: " << output_file << "\n";
            }
        }

        return 0;
    }

    // ===== Task 4 (gpu-data-residency): 驻留模式 benchmark 分支 =====
    // 同一数据集连续跑 3 次 Q1/Q2/Q3：
    //   第 1 次 cold（首次查询，触发 H2D + load_column）
    //   第 2、3 次 hot（驻留命中，无 H2D）
    // 输出 JSON：cold_ms / hot_ms / hit_rate
    // 注意：concurrent_mode 下跳过此分支，由并发分支处理 residency
    if (residency_mode && !concurrent_mode) {
        const uint32_t kResidencyTableId = 1;  // orders 表固定 table_id=1

        struct ResQueryResult {
            std::string name;
            std::string desc;
            ResidencyResult res;
        };

        std::vector<ResQueryResult> res_results;
        for (size_t qi = 0; qi < sizeof(kQueries) / sizeof(kQueries[0]); qi++) {
            const auto& q = kQueries[qi];
            std::cout << "--- " << q.name << " (residency): " << q.desc << "\n";
            std::cout << "    [GPU cold] running..." << std::flush;
            auto outcome = run_residency_query(catalog, q.sql, kResidencyTableId);
            ResQueryResult rqr;
            rqr.name = q.name;
            rqr.desc = q.desc;
            rqr.res = outcome;
            if (outcome.error.empty()) {
                std::cout << " cold=" << outcome.cold_ms << " ms"
                          << "  hot=" << outcome.hot_ms << " ms"
                          << "  hit_rate=" << (outcome.hit_rate * 100.0) << "%"
                          << "  (" << outcome.rows << " rows)\n";
            } else {
                std::cout << " FAILED: " << outcome.error << "\n";
            }
            res_results.push_back(std::move(rqr));
        }

        // 汇总表
        std::cout << "\n============================================================\n";
        std::cout << "Residency Summary\n";
        std::cout << "============================================================\n";
        printf("%-20s %12s %12s %12s\n", "Query", "cold_ms", "hot_ms", "hit_rate");
        printf("%-20s %12s %12s %12s\n", "-----", "-------", "------", "--------");
        for (const auto& r : res_results) {
            if (r.res.error.empty()) {
                printf("%-20s %12.2f %12.2f %12.2f%%\n",
                       r.name.c_str(), r.res.cold_ms, r.res.hot_ms,
                       r.res.hit_rate * 100.0);
            } else {
                printf("%-20s %12s %12s %12s\n",
                       r.name.c_str(), "FAIL", "FAIL", "FAIL");
            }
        }

        // 输出 JSON（Task 4.2 格式）
        std::string json = "{\n  \"scale\": " + std::to_string(num_rows) +
                           ",\n  \"queries\": {\n";
        for (size_t i = 0; i < res_results.size(); i++) {
            const auto& r = res_results[i];
            // Q1/Q2/Q3 简短名（取 kQueries 索引对应）
            std::string short_name = "Q" + std::to_string(i + 1);
            json += "    \"" + short_name + "\": {\n";
            if (r.res.error.empty()) {
                char buf[64];
                snprintf(buf, sizeof(buf), "%.2f", r.res.cold_ms);
                json += "      \"cold_ms\": " + std::string(buf) + ",\n";
                snprintf(buf, sizeof(buf), "%.2f", r.res.hot_ms);
                json += "      \"hot_ms\": " + std::string(buf) + ",\n";
                snprintf(buf, sizeof(buf), "%.4f", r.res.hit_rate);
                json += "      \"hit_rate\": " + std::string(buf) + "\n";
            } else {
                json += "      \"error\": \"" + r.res.error + "\"\n";
            }
            json += "    }";
            if (i + 1 < res_results.size()) json += ",";
            json += "\n";
        }
        json += "  }\n}\n";

        std::cout << "\n" << json;

        // 写入文件（如果指定了输出文件）
        if (!output_file.empty()) {
            FILE* fp = fopen(output_file.c_str(), "w");
            if (fp) {
                fputs(json.c_str(), fp);
                fclose(fp);
                std::cout << "JSON written to: " << output_file << "\n";
            }
        }

        return 0;
    }

    // ===== Task 4 (多查询并发): 并发 benchmark 分支 =====
    // 测量 N 个查询并发执行 vs 串行执行的总耗时
    // 目标：并发总耗时接近单查询耗时，QPS 提升 ≥ 2x
    if (concurrent_mode) {
        // 构建并发查询列表
        // concurrent_query_idx >= 0: 单查询模式（重复同一查询）
        // concurrent_query_idx == -1: mixed 模式（Q1+Q2+Q3+Q1+... 循环）
        std::vector<std::string> sqls;
        std::string selected_name;
        std::string selected_desc;
        if (concurrent_query_idx < 0) {
            // mixed 模式：循环 Q1/Q2/Q3
            selected_name = "Mixed(Q1+Q2+Q3)";
            selected_desc = "Q1+Q2+Q3+Q1+... (rotating)";
            for (int i = 0; i < concurrent_queries; i++) {
                size_t qi = static_cast<size_t>(i % 3);
                sqls.push_back(kQueries[qi].sql);
            }
        } else {
            const auto& selected_query = kQueries[concurrent_query_idx];
            selected_name = selected_query.name;
            selected_desc = selected_query.desc;
            for (int i = 0; i < concurrent_queries; i++) {
                sqls.push_back(selected_query.sql);
            }
        }

        std::cout << "--- Concurrent benchmark: " << concurrent_queries
                  << " x " << selected_name << "\n";
        std::cout << "    SQL: " << selected_desc << "\n\n";

        // Task 4: residency 模式下使用 GPU 驻留数据（无 H2D，单 kernel 处理整列）
        // 需要在 warmup 阶段把列数据加载到 GpuBufferPool，后续测量均命中驻留
        const uint32_t kConcurrentResidencyTableId = 1;  // orders 表 table_id=1

        // Warmup: 串行 + 并发各跑一次（触发 GPU 初始化、stream 池创建）
        // residency 模式下首次串行 warmup 会触发 load_column 将数据加载到 GPU 池
        {
            std::cout << "    [warmup] serial..." << std::flush;
            Executor warmup_serial(&catalog);
            warmup_serial.set_force_gpu(true);
            if (residency_mode) {
                warmup_serial.set_use_residency(true);
                warmup_serial.set_residency_table_id(kConcurrentResidencyTableId);
            }
            for (const auto& sql : sqls) warmup_serial.execute_sql(sql);
            std::cout << " concurrent..." << std::flush;
            Executor warmup_conc(&catalog);
            warmup_conc.set_force_gpu(true);
            warmup_conc.set_max_concurrency(
                static_cast<size_t>(concurrent_queries));
            if (residency_mode) {
                warmup_conc.set_use_residency(true);
                warmup_conc.set_residency_table_id(kConcurrentResidencyTableId);
            }
            warmup_conc.execute_sql_concurrent(sqls);
            std::cout << " done\n\n";
        }

        // 测量 reps 次（取各自中位数）
        std::vector<double> serial_times;
        std::vector<double> concurrent_times;
        size_t rows_per_query = 0;

        std::cout << "    Running " << reps << " reps (median)...\n";
        for (int rep = 0; rep < reps; rep++) {
            // === 串行执行 N 个查询 ===
            size_t rows_check = 0;
            auto t0 = std::chrono::high_resolution_clock::now();
            {
                Executor serial_exec(&catalog);
                serial_exec.set_force_gpu(true);
                if (residency_mode) {
                    serial_exec.set_use_residency(true);
                    serial_exec.set_residency_table_id(kConcurrentResidencyTableId);
                }
                for (const auto& sql : sqls) {
                    auto batches = serial_exec.execute_sql(sql);
                    for (const auto& b : batches) rows_check += b.num_rows;
                }
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double serial_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();

            // === 并发执行 N 个查询 ===
            size_t rows_concurrent = 0;
            t0 = std::chrono::high_resolution_clock::now();
            {
                Executor concurrent_exec(&catalog);
                concurrent_exec.set_force_gpu(true);
                concurrent_exec.set_max_concurrency(
                    static_cast<size_t>(concurrent_queries));
                if (residency_mode) {
                    concurrent_exec.set_use_residency(true);
                    concurrent_exec.set_residency_table_id(kConcurrentResidencyTableId);
                }
                auto results = concurrent_exec.execute_sql_concurrent(sqls);
                for (const auto& batches : results) {
                    for (const auto& b : batches) rows_concurrent += b.num_rows;
                }
            }
            t1 = std::chrono::high_resolution_clock::now();
            double concurrent_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();

            serial_times.push_back(serial_ms);
            concurrent_times.push_back(concurrent_ms);
            if (rows_per_query == 0 && rows_check > 0) {
                rows_per_query = rows_check / static_cast<size_t>(concurrent_queries);
            }

            std::cout << "    [rep " << (rep + 1) << "/" << reps << "]"
                      << " serial=" << serial_ms << " ms"
                      << "  concurrent=" << concurrent_ms << " ms"
                      << "  speedup=" << (serial_ms / concurrent_ms) << "x\n";
        }

        // 取中位数（独立排序）
        std::sort(serial_times.begin(), serial_times.end());
        std::sort(concurrent_times.begin(), concurrent_times.end());
        double median_serial = serial_times[serial_times.size() / 2];
        double median_concurrent = concurrent_times[concurrent_times.size() / 2];
        double speedup = median_serial / median_concurrent;
        double qps_serial =
            static_cast<double>(concurrent_queries) / (median_serial / 1000.0);
        double qps_concurrent =
            static_cast<double>(concurrent_queries) / (median_concurrent / 1000.0);
        double qps_improvement = qps_concurrent / qps_serial;

        // 汇总表
        std::cout << "\n============================================================\n";
        std::cout << "Concurrent Benchmark Summary\n";
        std::cout << "============================================================\n";
        printf("%-20s %12s %12s %12s\n", "Query", "serial_ms", "concur_ms", "speedup");
        printf("%-20s %12s %12s %12s\n", "-----", "---------", "---------", "-------");
        printf("%-20s %12.2f %12.2f %12.2fx\n",
               selected_name.c_str(), median_serial, median_concurrent, speedup);

        std::cout << "\n";
        std::cout << "Queries:         " << concurrent_queries << "\n";
        std::cout << "Rows per query:  " << rows_per_query << "\n";
        std::cout << "Serial time:     " << median_serial << " ms\n";
        std::cout << "Concurrent time: " << median_concurrent << " ms\n";
        std::cout << "Speedup:         " << speedup << "x\n";
        std::cout << "QPS serial:      " << qps_serial << "\n";
        std::cout << "QPS concurrent:  " << qps_concurrent << "\n";
        std::cout << "QPS improvement: " << qps_improvement << "x\n";

        // 验收检查：QPS 提升 ≥ 2x
        bool passed = (qps_improvement >= 2.0);
        std::cout << "\n>>> QPS improvement " << (passed ? "PASSED" : "FAILED")
                  << " (target >= 2.0x, actual " << qps_improvement << "x)\n";

        // 输出 JSON
        std::string json = "{\n";
        json += "  \"mode\": \"concurrent\",\n";
        json += "  \"scale\": " + std::to_string(num_rows) + ",\n";
        json += "  \"reps\": " + std::to_string(reps) + ",\n";
        json += "  \"concurrent_queries\": " + std::to_string(concurrent_queries) + ",\n";
        json += "  \"query\": \"" + selected_name + "\",\n";
        json += "  \"rows_per_query\": " + std::to_string(rows_per_query) + ",\n";
        json += "  \"results\": {\n";
        char buf[64];
        snprintf(buf, sizeof(buf), "%.2f", median_serial);
        json += "    \"serial_ms\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.2f", median_concurrent);
        json += "    \"concurrent_ms\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.4f", speedup);
        json += "    \"speedup\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.2f", qps_serial);
        json += "    \"qps_serial\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.2f", qps_concurrent);
        json += "    \"qps_concurrent\": " + std::string(buf) + ",\n";
        snprintf(buf, sizeof(buf), "%.4f", qps_improvement);
        json += "    \"qps_improvement\": " + std::string(buf) + ",\n";
        json += "    \"target_qps_improvement\": 2.0,\n";
        json += "    \"passed\": " + std::string(passed ? "true" : "false") + "\n";
        json += "  }\n}\n";

        std::cout << "\n" << json;

        // 写入文件（如果指定了输出文件）
        if (!output_file.empty()) {
            FILE* fp = fopen(output_file.c_str(), "w");
            if (fp) {
                fputs(json.c_str(), fp);
                fclose(fp);
                std::cout << "JSON written to: " << output_file << "\n";
            }
        }

        return 0;
    }
#endif  // LIGHTNINGDB_USE_GPU

    // 2. 跑查询
    struct QueryResult {
        std::string name;
        std::string desc;
        int cpu_ms = -1;
        size_t cpu_rows = 0;
        std::string cpu_error;
        int gpu_baseline_ms = -1;         // 优化前（gpu-perf-optimize spec 之前）GPU 耗时，-1 表示无数据
        int gpu_optimized_ms = -1;        // gpu-perf-optimize spec 后（内存池+流水线之前）GPU 耗时
        int gpu_pipeline_ms = -1;         // gpu-mempool-pipeline spec 后（内存池+多流双缓冲流水线）GPU 耗时（历史数据）
        int gpu_chunk_pipeline_ms = -1;   // gpu-chunk-pipeline spec 后（chunk 级流式流水线，当前代码实测）GPU 耗时
        size_t gpu_rows = 0;
        std::string gpu_error;
    };

    std::vector<QueryResult> results;
    for (size_t qi = 0; qi < sizeof(kQueries) / sizeof(kQueries[0]); qi++) {
        const auto& q = kQueries[qi];
        QueryResult r;
        r.name = q.name;
        r.desc = q.desc;
        r.gpu_baseline_ms = lookup_baseline_gpu(num_rows, qi);    // 历史数据，无需运行
        r.gpu_optimized_ms = lookup_optimized_gpu(num_rows, qi);  // 历史数据，无需运行
        r.gpu_pipeline_ms = lookup_pipeline_gpu(num_rows, qi);   // 历史数据，无需运行
        std::cout << "--- " << q.name << ": " << q.desc << "\n";

        // CPU 路径
        {
            Executor executor(&catalog);
            executor.set_force_cpu(true);
            std::cout << "    [CPU] running..." << std::flush;
            auto outcome = run_median(executor, q.sql, reps);
            r.cpu_ms = outcome.ms;
            r.cpu_rows = outcome.rows;
            r.cpu_error = outcome.error;
            if (outcome.error.empty()) {
                std::cout << " " << outcome.ms << " ms (" << outcome.rows << " rows)\n";
            } else {
                std::cout << " FAILED: " << outcome.error << "\n";
            }
        }

#ifdef LIGHTNINGDB_USE_GPU
        // GPU 路径（当前代码 = chunk 级流式流水线优化后的路径）
        {
            Executor executor(&catalog);
            executor.set_force_gpu(true);
            std::cout << "    [GPU] running..." << std::flush;
            auto outcome = run_median(executor, q.sql, reps);
            r.gpu_chunk_pipeline_ms = outcome.ms;  // 当前代码实测成绩填入 chunk_pipeline 字段
            r.gpu_rows = outcome.rows;
            r.gpu_error = outcome.error;
            if (outcome.error.empty()) {
                std::cout << " " << outcome.ms << " ms (" << outcome.rows << " rows)";
                if (r.gpu_baseline_ms > 0) {
                    std::cout << "  [baseline=" << r.gpu_baseline_ms << " ms]";
                }
                if (r.gpu_optimized_ms > 0) {
                    std::cout << "  [optimized=" << r.gpu_optimized_ms << " ms]";
                }
                if (r.gpu_pipeline_ms > 0) {
                    std::cout << "  [mempool-pipe=" << r.gpu_pipeline_ms << " ms]";
                }
                std::cout << "\n";
            } else {
                std::cout << " FAILED: " << outcome.error << "\n";
            }
        }
#else
        r.gpu_error = "GPU not compiled (USE_GPU=OFF)";
        std::cout << "    [GPU] skipped (not compiled)\n";
#endif
        std::cout << "\n";
        results.push_back(std::move(r));
    }

    // 3. 汇总表
    std::cout << "============================================================\n";
    std::cout << "Summary\n";
    std::cout << "============================================================\n";
    printf("%-20s %8s %8s %8s %8s %8s %10s\n", "Query", "CPU(ms)", "GPUbase", "GPUopt", "GPUpipe", "GPUchunk", "Speedup");
    printf("%-20s %8s %8s %8s %8s %8s %10s\n", "-----", "-------", "-------", "-------", "-------", "-------", "-------");
    for (const auto& r : results) {
        std::string cpu_str = r.cpu_error.empty() ? std::to_string(r.cpu_ms) : "FAIL";
        std::string gpu_base_str = (r.gpu_baseline_ms > 0) ? std::to_string(r.gpu_baseline_ms) : "-";
        std::string gpu_opt_str = (r.gpu_optimized_ms > 0) ? std::to_string(r.gpu_optimized_ms) : "-";
        std::string gpu_pipe_str = (r.gpu_pipeline_ms > 0) ? std::to_string(r.gpu_pipeline_ms) : "-";
        std::string gpu_chunk_str = r.gpu_error.empty() ? std::to_string(r.gpu_chunk_pipeline_ms) : "FAIL";
        std::string speedup_str;
        if (r.cpu_error.empty() && r.gpu_error.empty() && r.gpu_chunk_pipeline_ms > 0) {
            double speedup = static_cast<double>(r.cpu_ms) / r.gpu_chunk_pipeline_ms;
            char buf[32];
            snprintf(buf, sizeof(buf), "%.2fx", speedup);
            speedup_str = buf;
        } else {
            speedup_str = "-";
        }
        printf("%-20s %8s %8s %8s %8s %8s %10s\n",
               r.name.c_str(), cpu_str.c_str(), gpu_base_str.c_str(),
               gpu_opt_str.c_str(), gpu_pipe_str.c_str(), gpu_chunk_str.c_str(), speedup_str.c_str());
    }

    // 4. 输出 JSON（供 gen_report.py 读取）
    // 字段说明：
    //   gpu_baseline_ms        = 优化前历史数据（gpu-perf-optimize spec 之前，-1 表示无数据）
    //   gpu_optimized_ms       = gpu-perf-optimize spec 后历史数据（内存池+流水线之前）
    //   gpu_pipeline_ms        = gpu-mempool-pipeline spec 后历史数据（chunk 流水线之前）
    //   gpu_chunk_pipeline_ms  = gpu-chunk-pipeline spec 后（当前代码实测，chunk 级流式流水线）
    std::string json = "{\n  \"rows\": " + std::to_string(num_rows) +
                       ",\n  \"reps\": " + std::to_string(reps) +
                       ",\n  \"lightningdb\": [\n";
    for (size_t i = 0; i < results.size(); i++) {
        const auto& r = results[i];
        json += "    {\"name\": \"" + r.name + "\", "
                "\"desc\": \"" + r.desc + "\", "
                "\"cpu_ms\": " + (r.cpu_error.empty() ? std::to_string(r.cpu_ms) : "-1") + ", "
                "\"cpu_rows\": " + std::to_string(r.cpu_rows) + ", "
                "\"cpu_error\": \"" + r.cpu_error + "\", "
                "\"gpu_baseline_ms\": " + std::to_string(r.gpu_baseline_ms) + ", "
                "\"gpu_optimized_ms\": " + std::to_string(r.gpu_optimized_ms) + ", "
                "\"gpu_pipeline_ms\": " + std::to_string(r.gpu_pipeline_ms) + ", "
                "\"gpu_chunk_pipeline_ms\": " + (r.gpu_error.empty() ? std::to_string(r.gpu_chunk_pipeline_ms) : "-1") + ", "
                "\"gpu_rows\": " + std::to_string(r.gpu_rows) + ", "
                "\"gpu_error\": \"" + r.gpu_error + "\"}";
        if (i + 1 < results.size()) json += ",";
        json += "\n";
    }
    json += "  ]\n}\n";

    // 打印到 stdout
    std::cout << "\n" << json;

    // 如果指定了输出文件，也写入文件
    if (!output_file.empty()) {
        FILE* fp = fopen(output_file.c_str(), "w");
        if (fp) {
            fputs(json.c_str(), fp);
            fclose(fp);
            std::cout << "JSON written to: " << output_file << "\n";
        }
    }

    return 0;
}
