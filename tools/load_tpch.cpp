// TPC-H 数据加载器（M10 Task 25.1）
//
// 用法：
//   load_tpch [scale_factor]
//
// 在内存中生成 TPC-H 风格数据并加载到 LightningDB Catalog。
// 由于 LightningDB 暂未实现持久化存储，此工具演示加载流程并打印表统计信息。
//
// bench/tpch_bench.cpp 复用相同的 tpch_data.h 头文件直接在内存中生成数据，
// 避免 CSV 中转开销，确保 benchmark 测量的是查询执行时间而非 IO 时间。

#include <chrono>
#include <iostream>
#include "storage/catalog/catalog.h"
#include "storage/table/table.h"
#include "tools/tpch_data.h"

int main(int argc, char** argv) {
    using namespace lightningdb;
    using namespace lightningdb::tpch;

    double sf = 1.0;
    if (argc >= 2) sf = std::stod(argv[1]);

    ScaleFactors scale;
    scale.customer_count = static_cast<int>(100'000 * sf);
    scale.order_count = static_cast<int>(1'000'000 * sf);
    scale.lineitem_count = static_cast<int>(4'000'000 * sf);

    std::cout << "Loading TPC-H data (sf=" << sf << ") into LightningDB Catalog...\n";
    std::cout << "  customer: " << scale.customer_count << " rows\n";
    std::cout << "  orders:   " << scale.order_count << " rows\n";
    std::cout << "  lineitem: " << scale.lineitem_count << " rows\n\n";

    auto t0 = std::chrono::high_resolution_clock::now();

    Catalog catalog;
    load_all_tables(catalog, scale);

    auto t1 = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    std::cout << "Load completed in " << ms << " ms\n\n";
    std::cout << "Catalog statistics:\n";
    std::cout << "  Total tables: " << catalog.table_count() << "\n";

    const char* table_names[] = {"region", "nation", "customer", "orders", "lineitem"};
    for (const auto& name : table_names) {
        Table* t = catalog.get_table(name);
        if (!t) {
            std::cout << "  [MISSING] " << name << "\n";
            continue;
        }
        std::cout << "  " << name << ": " << t->row_count() << " rows, "
                  << t->chunk_count() << " chunks, "
                  << t->schema().column_count() << " columns"
                  << " (";
        for (size_t i = 0; i < t->schema().column_count(); i++) {
            const auto& col = t->schema().column(i);
            std::cout << col.name << ":" << type_name(col.type);
            if (i + 1 < t->schema().column_count()) std::cout << ", ";
        }
        std::cout << ")\n";
    }

    return 0;
}
