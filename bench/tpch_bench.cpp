// M10 TPC-H Benchmark：5 个简化查询的 CPU vs GPU 对比
//
// 用法：
//   tpch_bench [scale_factor] [repetitions]
//
// 默认 sf=0.5（customer 50K / orders 500K / lineitem 2M），reps=3
//   sf=1.0 生成完整 sf1 数据（customer 100K / orders 1M / lineitem 4M）
//
// 5 个简化 TPC-H 查询（Q1/Q3/Q5/Q8/Q10）：
//   Q1  — SCAN + AGG        ：lineitem GROUP BY l_linestatus + SUM + COUNT
//   Q3  — JOIN + AGG        ：customer JOIN orders + GROUP BY c_nationkey
//   Q5  — JOIN（大规模）    ：orders JOIN lineitem（~2M 输出行）
//   Q8  — JOIN + FILTER     ：customer JOIN orders WHERE o_totalprice > 9000（~10% 选择性）
//   Q10 — JOIN + FILTER + PROJECT：customer JOIN orders WHERE o_totalprice > 1000（~90%）
//
// 简化说明（详见 results/tpch_results.md）：
//   - GROUP BY 单列 INT64（当前 AggOperator 限制）
//   - SUM/COUNT 参数为 INT64（当前 AggOperator 限制）
//   - JOIN 只支持单等值条件（当前 HashJoin 限制）
//   - 不支持子查询、CASE WHEN、多表 GROUP BY 等 TPC-H 复杂语法

#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include "executor/pipeline/pipeline.h"
#include "sql/parser/sql_parser.h"
#include "storage/catalog/catalog.h"
#include "tools/tpch_data.h"

namespace lightningdb {

namespace {

struct QueryResult {
    std::string name;
    std::string sql;
    std::string description;
    int cpu_ms = -1;   // -1 表示失败/跳过
    int gpu_ms = -1;
    size_t cpu_rows = 0;
    size_t gpu_rows = 0;
    std::string cpu_error;
    std::string gpu_error;
    std::string note;  // 查询特定说明
};

// 执行一次查询，返回耗时（ms）和输出行数。失败时填充 error。
struct RunOutcome {
    int ms = -1;
    size_t rows = 0;
    std::string error;
};

static RunOutcome run_query_once(Executor& executor, const std::string& sql) {
    RunOutcome out;
    SQLParser parser;
    std::unique_ptr<LogicalPlanNode> plan;
    try {
        plan = parser.parse(sql);
    } catch (const std::exception& e) {
        out.error = std::string("parse: ") + e.what();
        return out;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<Batch> batches;
    try {
        batches = executor.execute(*plan);
    } catch (const std::exception& e) {
        out.error = std::string("execute: ") + e.what();
        return out;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    out.ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

    size_t rows = 0;
    for (const auto& b : batches) rows += b.num_rows;
    out.rows = rows;
    return out;
}

// 跑 N 次取最小值（warmup 1 次 + N 次正式测量）
static RunOutcome run_query_n(Executor& executor, const std::string& sql, int reps) {
    RunOutcome best;
    best.ms = INT_MAX;

    // warmup 1 次（不计时，只验证正确性）
    auto warmup = run_query_once(executor, sql);
    if (!warmup.error.empty()) return warmup;
    best.rows = warmup.rows;

    // 正式测量
    for (int i = 0; i < reps; i++) {
        auto r = run_query_once(executor, sql);
        if (!r.error.empty()) return r;
        if (r.ms < best.ms) best.ms = r.ms;
    }
    return best;
}

static const char* kQueries[] = {
    // Q1: 纯聚合（lineitem 4M 行 → 2 个分组）
    "SELECT l_linestatus, SUM(l_quantity), COUNT(*) FROM lineitem GROUP BY l_linestatus",
    // Q3: JOIN + 聚合（customer JOIN orders → 25 个分组 by nationkey）
    "SELECT c_nationkey, SUM(o_totalprice), COUNT(*) FROM customer JOIN orders ON c_custkey = o_custkey GROUP BY c_nationkey",
    // Q5: 大规模 JOIN（orders JOIN lineitem，输出行数 = lineitem 行数）
    "SELECT * FROM orders JOIN lineitem ON o_orderkey = l_orderkey",
    // Q8: JOIN + 重过滤（o_totalprice > 9000，约 10% 通过）
    "SELECT * FROM customer JOIN orders ON c_custkey = o_custkey WHERE o_totalprice > 9000",
    // Q10: JOIN + 轻过滤 + 投影（o_totalprice > 1000，约 90% 通过）
    "SELECT c_custkey, o_totalprice FROM customer JOIN orders ON c_custkey = o_custkey WHERE o_totalprice > 1000",
};

static const char* kQueryNames[] = {"Q1", "Q3", "Q5", "Q8", "Q10"};
static const char* kQueryDescs[] = {
    "SCAN + AGG (lineitem GROUP BY l_linestatus)",
    "JOIN + AGG (customer JOIN orders GROUP BY c_nationkey)",
    "JOIN large-scale (orders JOIN lineitem)",
    "JOIN + FILTER heavy (o_totalprice > 9000, ~10%)",
    "JOIN + FILTER light + PROJECT (o_totalprice > 1000, ~90%)",
};

}  // namespace

}  // namespace lightningdb

int main(int argc, char** argv) {
    using namespace lightningdb;

    double sf = 0.5;
    int reps = 3;
    if (argc >= 2) sf = std::stod(argv[1]);
    if (argc >= 3) reps = std::atoi(argv[2]);

    tpch::ScaleFactors scale;
    scale.customer_count = static_cast<int>(100'000 * sf);
    scale.order_count = static_cast<int>(1'000'000 * sf);
    scale.lineitem_count = static_cast<int>(4'000'000 * sf);

    std::cout << "============================================================\n";
    std::cout << "LightningDB TPC-H Benchmark (M10)\n";
    std::cout << "============================================================\n";
    std::cout << "Scale factor: " << sf << "\n";
    std::cout << "  customer: " << scale.customer_count << " rows\n";
    std::cout << "  orders:   " << scale.order_count << " rows\n";
    std::cout << "  lineitem: " << scale.lineitem_count << " rows\n";
    std::cout << "Repetitions: " << reps << " (take min, +1 warmup)\n";
#ifdef LIGHTNINGDB_USE_GPU
    std::cout << "GPU: enabled\n";
#else
    std::cout << "GPU: disabled (recompile with -DUSE_GPU=ON to enable)\n";
#endif
    std::cout << "============================================================\n\n";

    // 1. 生成数据
    std::cout << "Generating data..." << std::flush;
    auto t0 = std::chrono::high_resolution_clock::now();
    Catalog catalog;
    tpch::load_all_tables(catalog, scale);
    auto t1 = std::chrono::high_resolution_clock::now();
    auto gen_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    std::cout << " done (" << gen_ms << " ms)\n\n";

    // 2. 跑 5 个查询
    std::vector<QueryResult> results;
    for (int i = 0; i < 5; i++) {
        QueryResult r;
        r.name = kQueryNames[i];
        r.sql = kQueries[i];
        r.description = kQueryDescs[i];
        std::cout << "--- " << r.name << ": " << r.description << "\n";
        std::cout << "    SQL: " << r.sql << "\n";

        // CPU 路径
        {
            Executor executor(&catalog);
            executor.set_force_cpu(true);
            std::cout << "    [CPU] running..." << std::flush;
            auto outcome = run_query_n(executor, r.sql, reps);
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
        // GPU 路径
        {
            Executor executor(&catalog);
            executor.set_force_gpu(true);
            std::cout << "    [GPU] running..." << std::flush;
            auto outcome = run_query_n(executor, r.sql, reps);
            r.gpu_ms = outcome.ms;
            r.gpu_rows = outcome.rows;
            r.gpu_error = outcome.error;
            if (outcome.error.empty()) {
                std::cout << " " << outcome.ms << " ms (" << outcome.rows << " rows)\n";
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
    printf("%-6s %-45s %10s %10s %10s\n", "Query", "Description", "CPU(ms)", "GPU(ms)", "Speedup");
    printf("%-6s %-45s %10s %10s %10s\n", "-----", "-----------", "-------", "-------", "-------");
    for (const auto& r : results) {
        std::string cpu_str = r.cpu_error.empty() ? std::to_string(r.cpu_ms) : "FAIL";
        std::string gpu_str = r.gpu_error.empty() ? std::to_string(r.gpu_ms) : "FAIL";
        std::string speedup_str;
        if (r.cpu_error.empty() && r.gpu_error.empty() && r.gpu_ms > 0) {
            double speedup = static_cast<double>(r.cpu_ms) / r.gpu_ms;
            char buf[32];
            snprintf(buf, sizeof(buf), "%.2fx", speedup);
            speedup_str = buf;
        } else {
            speedup_str = "-";
        }
        printf("%-6s %-45.45s %10s %10s %10s\n",
               r.name.c_str(), r.description.c_str(),
               cpu_str.c_str(), gpu_str.c_str(), speedup_str.c_str());
    }
    std::cout << "\n";

    // 4. 输出结果到文件（供 results/tpch_results.md 引用）
    FILE* fp = fopen("results/tpch_bench_raw.txt", "w");
    if (fp) {
        fprintf(fp, "LightningDB TPC-H Benchmark\n");
        fprintf(fp, "sf=%f reps=%d\n", sf, reps);
        fprintf(fp, "customer=%d orders=%d lineitem=%d\n\n",
                scale.customer_count, scale.order_count, scale.lineitem_count);
        for (const auto& r : results) {
            fprintf(fp, "%s | %s\n", r.name.c_str(), r.description.c_str());
            fprintf(fp, "  SQL: %s\n", r.sql.c_str());
            fprintf(fp, "  CPU: %s ms=%d rows=%zu\n",
                    r.cpu_error.empty() ? "OK" : "FAIL",
                    r.cpu_ms, r.cpu_rows);
            if (!r.cpu_error.empty()) fprintf(fp, "  CPU error: %s\n", r.cpu_error.c_str());
            fprintf(fp, "  GPU: %s ms=%d rows=%zu\n",
                    r.gpu_error.empty() ? "OK" : "FAIL",
                    r.gpu_ms, r.gpu_rows);
            if (!r.gpu_error.empty()) fprintf(fp, "  GPU error: %s\n", r.gpu_error.c_str());
            fprintf(fp, "\n");
        }
        fclose(fp);
        std::cout << "Raw results written to: results/tpch_bench_raw.txt\n";
    }

    return 0;
}
