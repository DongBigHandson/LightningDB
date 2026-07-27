// TPC-H 风格数据生成器（M10 Task 25.1）
//
// 用法：
//   gen_tpch_data [输出目录] [scale_factor]
//
// 默认输出到 ./data/，sf=1 生成：
//   region.csv   (5 行)
//   nation.csv   (25 行)
//   customer.csv (100K 行)
//   orders.csv   (1M 行)
//   lineitem.csv (4M 行)
//
// CSV 格式：逗号分隔，无引号，第一行为表头。
// 由于 LightningDB 暂未实现 CSV 持久化加载，此工具主要用于：
//   1. 验证数据生成逻辑正确性
//   2. 供外部工具（如 Python pandas）分析数据分布
//   3. 供 load_tpch 工具读回并加载到 Catalog

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include "tools/tpch_data.h"

namespace lightningdb {
namespace tpch {

namespace fs = std::filesystem;

// 把 region 表导出为 CSV
static void dump_region_csv(const Table& table, const fs::path& path) {
    std::ofstream out(path);
    out << "r_regionkey,r_name\n";
    for (const auto& chunk : table.chunks()) {
        auto* key_col = static_cast<Int64Column*>(chunk->column(0));
        auto* name_col = static_cast<StringColumn*>(chunk->column(1));
        for (size_t i = 0; i < chunk->row_count(); i++) {
            out << key_col->get(i) << "," << name_col->get_value(i) << "\n";
        }
    }
}

// 把 nation 表导出为 CSV
static void dump_nation_csv(const Table& table, const fs::path& path) {
    std::ofstream out(path);
    out << "n_nationkey,n_name,n_regionkey\n";
    for (const auto& chunk : table.chunks()) {
        auto* key_col = static_cast<Int64Column*>(chunk->column(0));
        auto* name_col = static_cast<StringColumn*>(chunk->column(1));
        auto* region_col = static_cast<Int64Column*>(chunk->column(2));
        for (size_t i = 0; i < chunk->row_count(); i++) {
            out << key_col->get(i) << "," << name_col->get_value(i)
                << "," << region_col->get(i) << "\n";
        }
    }
}

// 把 customer 表导出为 CSV
static void dump_customer_csv(const Table& table, const fs::path& path) {
    std::ofstream out(path);
    out << "c_custkey,c_name,c_nationkey\n";
    for (const auto& chunk : table.chunks()) {
        auto* key_col = static_cast<Int64Column*>(chunk->column(0));
        auto* name_col = static_cast<StringColumn*>(chunk->column(1));
        auto* nation_col = static_cast<Int64Column*>(chunk->column(2));
        for (size_t i = 0; i < chunk->row_count(); i++) {
            out << key_col->get(i) << "," << name_col->get_value(i)
                << "," << nation_col->get(i) << "\n";
        }
    }
}

// 把 orders 表导出为 CSV
static void dump_orders_csv(const Table& table, const fs::path& path) {
    std::ofstream out(path);
    out << "o_orderkey,o_custkey,o_totalprice,o_orderdate\n";
    for (const auto& chunk : table.chunks()) {
        auto* order_col = static_cast<Int64Column*>(chunk->column(0));
        auto* cust_col = static_cast<Int64Column*>(chunk->column(1));
        auto* price_col = static_cast<Int64Column*>(chunk->column(2));
        auto* date_col = static_cast<Int64Column*>(chunk->column(3));
        for (size_t i = 0; i < chunk->row_count(); i++) {
            out << order_col->get(i) << "," << cust_col->get(i)
                << "," << price_col->get(i) << "," << date_col->get(i) << "\n";
        }
    }
}

// 把 lineitem 表导出为 CSV
static void dump_lineitem_csv(const Table& table, const fs::path& path) {
    std::ofstream out(path);
    out << "l_orderkey,l_linenumber,l_quantity,l_extendedprice,l_returnflag,l_linestatus\n";
    for (const auto& chunk : table.chunks()) {
        auto* order_col = static_cast<Int64Column*>(chunk->column(0));
        auto* line_col = static_cast<Int64Column*>(chunk->column(1));
        auto* qty_col = static_cast<Int64Column*>(chunk->column(2));
        auto* price_col = static_cast<Int64Column*>(chunk->column(3));
        auto* flag_col = static_cast<Int64Column*>(chunk->column(4));
        auto* status_col = static_cast<Int64Column*>(chunk->column(5));
        for (size_t i = 0; i < chunk->row_count(); i++) {
            out << order_col->get(i) << "," << line_col->get(i)
                << "," << qty_col->get(i) << "," << price_col->get(i)
                << "," << flag_col->get(i) << "," << status_col->get(i) << "\n";
        }
    }
}

}  // namespace tpch
}  // namespace lightningdb

int main(int argc, char** argv) {
    using namespace lightningdb::tpch;
    namespace fs = std::filesystem;

    std::string out_dir = "./data";
    double sf = 1.0;
    if (argc >= 2) out_dir = argv[1];
    if (argc >= 3) sf = std::stod(argv[2]);

    ScaleFactors scale;
    scale.customer_count = static_cast<int>(100'000 * sf);
    scale.order_count = static_cast<int>(1'000'000 * sf);
    scale.lineitem_count = static_cast<int>(4'000'000 * sf);

    fs::create_directories(out_dir);

    std::cout << "Generating TPC-H data (sf=" << sf << ") to: " << out_dir << "\n";
    std::cout << "  customer: " << scale.customer_count << " rows\n";
    std::cout << "  orders:   " << scale.order_count << " rows\n";
    std::cout << "  lineitem: " << scale.lineitem_count << " rows\n";

    auto t0 = std::chrono::high_resolution_clock::now();

    std::cout << "[1/5] Generating region table..." << std::flush;
    auto region = make_region_table();
    dump_region_csv(*region, fs::path(out_dir) / "region.csv");
    std::cout << " done (" << region->row_count() << " rows)\n";

    std::cout << "[2/5] Generating nation table..." << std::flush;
    auto nation = make_nation_table();
    dump_nation_csv(*nation, fs::path(out_dir) / "nation.csv");
    std::cout << " done (" << nation->row_count() << " rows)\n";

    std::cout << "[3/5] Generating customer table..." << std::flush;
    auto customer = make_customer_table(scale.customer_count);
    dump_customer_csv(*customer, fs::path(out_dir) / "customer.csv");
    std::cout << " done (" << customer->row_count() << " rows)\n";

    std::cout << "[4/5] Generating orders table..." << std::flush;
    auto orders = make_orders_table(scale.order_count, scale.customer_count);
    dump_orders_csv(*orders, fs::path(out_dir) / "orders.csv");
    std::cout << " done (" << orders->row_count() << " rows)\n";

    std::cout << "[5/5] Generating lineitem table..." << std::flush;
    auto lineitem = make_lineitem_table(scale.lineitem_count, scale.order_count);
    dump_lineitem_csv(*lineitem, fs::path(out_dir) / "lineitem.csv");
    std::cout << " done (" << lineitem->row_count() << " rows)\n";

    auto t1 = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    std::cout << "\nTotal generation time: " << ms << " ms\n";

    // 输出文件大小统计
    std::cout << "\nOutput files:\n";
    for (const auto& name : {"region.csv", "nation.csv", "customer.csv",
                              "orders.csv", "lineitem.csv"}) {
        fs::path p = fs::path(out_dir) / name;
        if (fs::exists(p)) {
            auto size = fs::file_size(p);
            std::cout << "  " << name << ": "
                      << size / 1024 << " KB"
                      << (size > 1024 * 1024 ? " (" + std::to_string(size / 1024 / 1024) + " MB)" : "")
                      << "\n";
        }
    }

    return 0;
}
