// LightningDB 交互式 SQL 控制台
// 用法：lightningdb_cli [--residency] [--gpu] [--cpu]
// 启动后进入交互模式，支持 SQL 语句（CREATE TABLE / INSERT / SELECT）
// 输入 ; 执行当前语句，输入 exit 退出
//
// UI 输出统一使用英文，避免在 Windows cmd / 经典 PowerShell 中乱码。
// 源码注释保留中文。

#ifdef _WIN32
#include <windows.h>
#endif

#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include "executor/pipeline/pipeline.h"
#include "storage/catalog/catalog.h"
#include "storage/table/table.h"
#include "storage/column/column.h"

#ifdef LIGHTNINGDB_USE_GPU
#include "gpu/memory/gpu_buffer_pool.cuh"
#include "gpu/memory/gpu_memory_pool.cuh"
#include "gpu/stream/stream_manager.cuh"
#endif

using namespace lightningdb;

// 预加载示例数据：orders 表（100万行）
static void load_sample_data(Catalog& catalog) {
    if (catalog.has_table("orders")) return;

    Schema schema({{"id", TypeId::INT64},
                   {"customer_id", TypeId::INT64},
                   {"amount", TypeId::INT64}});
    catalog.create_table("orders", schema);
    Table* orders = catalog.get_table("orders");

    std::cout << "Generating sample data (1,000,000 rows for table orders)..." << std::flush;
    std::vector<std::vector<InsertValue>> rows;
    rows.reserve(1000000);
    for (int i = 0; i < 1000000; ++i) {
        rows.push_back({
            InsertValue::make_int(i),                          // id
            InsertValue::make_int(i % 10000),                  // customer_id (0-9999)
            InsertValue::make_int(100 + (i * 7) % 9900)        // amount (100-9999)
        });
    }
    orders->insert_rows(rows);
    std::cout << "done\n  table orders: 1,000,000 rows\n  columns: id, customer_id, amount\n\n";
}

// 打印 Batch 结果
static void print_batches(const std::vector<Batch>& batches) {
    size_t total_rows = 0;
    bool header_printed = false;

    for (const auto& batch : batches) {
        if (batch.columns.empty() || batch.num_rows == 0) continue;

        // 打印列头（第一次）
        if (!header_printed) {
            for (size_t i = 0; i < batch.schema.column_count(); ++i) {
                if (i > 0) std::cout << " | ";
                std::cout << batch.schema.column(i).name;
            }
            std::cout << "\n";
            std::cout << std::string(80, '-') << "\n";
            header_printed = true;
        }

        // 打印行数据
        for (size_t row = 0; row < batch.num_rows; ++row) {
            if (total_rows >= 50) {
                std::cout << "... (showing first 50 rows only)\n";
                return;
            }
            for (size_t col = 0; col < batch.columns.size(); ++col) {
                if (col > 0) std::cout << " | ";
                Column* column = batch.columns[col];
                TypeId t = column->type();
                if (t == TypeId::INT64) {
                    std::cout << static_cast<Int64Column*>(column)->get(row);
                } else if (t == TypeId::INT32) {
                    std::cout << static_cast<Int32Column*>(column)->get(row);
                } else if (t == TypeId::FLOAT) {
                    std::cout << static_cast<FloatColumn*>(column)->get(row);
                } else if (t == TypeId::DOUBLE) {
                    std::cout << static_cast<DoubleColumn*>(column)->get(row);
                } else if (t == TypeId::STRING) {
                    std::cout << static_cast<StringColumn*>(column)->get_value(row);
                } else {
                    std::cout << "?";
                }
            }
            std::cout << "\n";
            total_rows++;
        }
    }

    if (total_rows == 0) {
        std::cout << "(empty result set)\n";
    } else {
        std::cout << total_rows << " row(s) in total\n";
    }
}

static void print_help() {
    std::cout << R"(
LightningDB Interactive SQL Console
===================================
Supported SQL:
  CREATE TABLE name (col TYPE, ...);    create table (INT/BIGINT/FLOAT/DOUBLE/VARCHAR)
  INSERT INTO name VALUES (...), (...);  batch insert
  SELECT ... FROM table [WHERE ...] [GROUP BY ...] [ORDER BY ...];

Commands (no semicolon needed):
  exit / quit      quit the console
  help             show this help
  tables           list known tables
  schema <table>   show table schema
  residency on     enable GPU data residency (hot query acceleration)
  residency off    disable GPU data residency
  gpu / cpu / auto force GPU / CPU / auto backend selection
  clear            clear current input buffer

Examples:
  CREATE TABLE t (a INT, b INT);
  INSERT INTO t VALUES (1, 10), (2, 20), (3, 30);
  SELECT SUM(a) FROM t;
  SELECT customer_id, SUM(amount) FROM orders GROUP BY customer_id;
===================================
)" << std::endl;
}

int main(int argc, char** argv) {
    // Windows: 切换控制台到 UTF-8，避免任何残留非 ASCII 字符乱码。
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    bool use_residency = false;
    bool force_gpu = false;
    bool force_cpu = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--residency") use_residency = true;
        else if (arg == "--gpu") force_gpu = true;
        else if (arg == "--cpu") force_cpu = true;
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: lightningdb_cli [--residency] [--gpu] [--cpu]\n";
            return 0;
        }
    }

    std::cout << "====================================\n";
    std::cout << "  LightningDB Interactive SQL Console\n";
    std::cout << "====================================\n";
    std::cout << "Type 'help' for help, 'exit' to quit.\n\n";

    Catalog catalog;
    load_sample_data(catalog);

    Executor exec(&catalog);

#ifdef LIGHTNINGDB_USE_GPU
    if (use_residency) {
        exec.set_use_residency(true);
        exec.set_residency_table_id(1);
        std::cout << "[GPU data residency enabled]\n";
    }

    // GPU 预热：主动触发 CUDA context / StreamManager / MemoryPool 的初始化，
    // 并预分配一块显存让内存池有缓存块可复用。
    // 否则首次 GPU 查询会承担 50-70ms 的初始化开销，给用户造成"第一次特别慢"的错觉。
    {
        std::cout << "Warming up GPU runtime..." << std::flush;
        auto t0 = std::chrono::high_resolution_clock::now();
        // 1) 触发 GpuStreamManager 单例构造（创建 10 个 stream + event）
        auto& stream_mgr = GpuStreamManager::instance();
        // 2) 触发 GpuMemoryPool 单例构造 + 首次 cudaMallocAsync 向驱动申请显存
        //    分配 1MB 再立即释放，让池里留一个可复用的块
        cudaStream_t s = stream_mgr.get_stream(0);
        void* dummy = GpuMemoryPool::instance().allocate(1 << 20, s);  // 1MB
        cudaStreamSynchronize(s);
        GpuMemoryPool::instance().deallocate(dummy, s);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "done (" << ms << " ms)\n\n";
    }
#endif
    if (force_gpu) { exec.set_force_gpu(true); std::cout << "[GPU mode forced]\n"; }
    if (force_cpu) { exec.set_force_cpu(true); std::cout << "[CPU mode forced]\n"; }

    std::string buffer;

    std::cout << "lightningdb> " << std::flush;
    std::string line;
    while (std::getline(std::cin, line)) {
        // 去除首尾空格
        size_t start = line.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) {
            if (buffer.empty()) std::cout << "lightningdb> " << std::flush;
            else std::cout << "    ...> " << std::flush;
            continue;
        }
        line = line.substr(start);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r')) line.pop_back();

        // 单行命令（不进入 buffer）
        if (buffer.empty()) {
            if (line == "exit" || line == "quit") {
                std::cout << "Bye!\n";
                return 0;
            }
            if (line == "help") { print_help(); std::cout << "lightningdb> " << std::flush; continue; }
            if (line == "clear") { buffer.clear(); std::cout << "lightningdb> " << std::flush; continue; }
            if (line == "tables") {
                std::cout << "Tables: (catalog has no list API; known table: orders)\n";
                if (catalog.has_table("orders")) std::cout << "  orders (1000000 rows)\n";
                std::cout << "lightningdb> " << std::flush;
                continue;
            }
            if (line.rfind("schema ", 0) == 0) {
                std::string tname = line.substr(7);
                Table* t = catalog.get_table(tname);
                if (!t) { std::cout << "Table not found: " << tname << "\n"; }
                else {
                    std::cout << "Schema of table " << tname << ":\n";
                    for (const auto& c : t->schema().columns()) {
                        std::cout << "  " << c.name << " " << type_name(c.type) << "\n";
                    }
                    std::cout << "Rows: " << t->row_count() << "\n";
                }
                std::cout << "lightningdb> " << std::flush;
                continue;
            }
#ifdef LIGHTNINGDB_USE_GPU
            if (line == "residency on") {
                exec.set_use_residency(true);
                exec.set_residency_table_id(1);
                std::cout << "[GPU data residency enabled]\n";
                std::cout << "lightningdb> " << std::flush;
                continue;
            }
            if (line == "residency off") {
                exec.set_use_residency(false);
                std::cout << "[GPU data residency disabled]\n";
                std::cout << "lightningdb> " << std::flush;
                continue;
            }
#endif
            if (line == "gpu" || line == "gpu on") { exec.set_force_gpu(true); exec.set_force_cpu(false); std::cout << "[GPU forced]\n"; std::cout << "lightningdb> " << std::flush; continue; }
            if (line == "cpu" || line == "cpu on") { exec.set_force_cpu(true); exec.set_force_gpu(false); std::cout << "[CPU forced]\n"; std::cout << "lightningdb> " << std::flush; continue; }
            if (line == "auto") { exec.set_force_gpu(false); exec.set_force_cpu(false); std::cout << "[Auto mode]\n"; std::cout << "lightningdb> " << std::flush; continue; }
        }

        // SQL 累积，遇到 ; 执行
        buffer += " " + line;
        std::string trimmed = buffer;
        while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\t')) trimmed.pop_back();

        if (!trimmed.empty() && trimmed.back() == ';') {
            trimmed.pop_back();  // 去掉 ;
            while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\t')) trimmed.pop_back();

            if (trimmed.empty()) { buffer.clear(); std::cout << "lightningdb> " << std::flush; continue; }

            auto t0 = std::chrono::high_resolution_clock::now();
            try {
                std::vector<Batch> results = exec.execute_sql(trimmed);
                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                if (results.empty()) {
                    std::cout << "OK (" << ms << " ms)\n";
                } else {
                    print_batches(results);
                    std::cout << "Elapsed: " << ms << " ms";
#ifdef LIGHTNINGDB_USE_GPU
                    if (exec.last_used_gpu()) std::cout << " [GPU]";
                    else std::cout << " [CPU]";
#endif
                    std::cout << "\n";
                }
            } catch (const std::exception& e) {
                std::cout << "Error: " << e.what() << "\n";
            }
            buffer.clear();
        }
        std::cout << (buffer.empty() ? "lightningdb> " : "    ...> ") << std::flush;
    }

    return 0;
}
