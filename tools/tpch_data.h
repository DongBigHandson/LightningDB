// TPC-H 风格简化数据集生成器（M10 Task 25.1）
//
// 由于 TPC-H dbgen 在 Windows 编译麻烦，改用合成数据生成器。
// 不严格符合 TPC-H 规范，但表结构和查询语义对齐。
//
// 数据规模（sf=1，可在生成时按比例缩放）：
//   - region:   5 行
//   - nation:   25 行
//   - customer: 100K 行
//   - orders:   1M 行（每个 customer 约 10 个 order）
//   - lineitem: 4M 行（每个 order 约 4 个 lineitem）
//
// 简化点：
//   - l_returnflag / l_linestatus 用 INT64（0/1）替代 STRING，方便 GROUP BY
//     （当前 AggOperator 只支持 INT64 GROUP BY）
//   - o_totalprice / l_extendedprice / l_quantity 用 INT64 替代 DOUBLE
//     （当前 AggOperator 的 SUM/AVG 只支持 INT64 参数）
//   - 日期用 INT64 epoch days 近似
//
// 数据特征（保证 join 可行、过滤有选择性）：
//   - orders.o_custkey 均匀分布于 [1, customer_count]，保证 customer JOIN orders 命中率 100%
//   - lineitem.l_orderkey 均匀分布于 [1, order_count]，保证 orders JOIN lineitem 命中率 100%
//   - o_totalprice 范围 [100, 10000]，WHERE o_totalprice > 9000 选择性约 10%
//   - l_quantity 范围 [1, 50]，WHERE l_quantity > 45 选择性约 10%
//   - l_returnflag: 10% 为 1（R），90% 为 0（N）
//   - l_linestatus: 50% 为 0（O），50% 为 1（F）

#pragma once

#include <memory>
#include <string>
#include <vector>
#include "storage/catalog/catalog.h"
#include "storage/column/column.h"
#include "storage/table/table.h"

namespace lightningdb {
namespace tpch {

// 默认数据规模（sf=1）
struct ScaleFactors {
    int region_count = 5;
    int nation_count = 25;
    int customer_count = 100'000;
    int order_count = 1'000'000;
    int lineitem_count = 4'000'000;
};

// 简单确定性伪随机（保证可复现，不依赖 std::random 设备种子）
// 线性同余生成器（LCG），参数取自 PCG/Knuth 推荐的 64 位常量
inline uint64_t lcg_next(uint64_t& state) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state;
}

// 取 [0, range) 范围内的伪随机数
// 注意：LCG 的低位周期很短（LSB 交替 0/1），所以用高 32 位做映射，
// 否则每行调用偶数次 lcg_rand 时 LSB 会重复，导致 l_linestatus 等列只有 1 个分组。
inline uint64_t lcg_rand(uint64_t& state, uint64_t range) {
    if (range == 0) return 0;
    uint64_t v = lcg_next(state);
    return (v >> 32) % range;
}

// region 表：5 行
// r_regionkey INT64, r_name STRING
inline std::unique_ptr<Table> make_region_table() {
    static const char* kRegionNames[] = {
        "AFRICA", "AMERICA", "ASIA", "EUROPE", "MIDDLE EAST"
    };
    Schema schema({{"r_regionkey", TypeId::INT64},
                   {"r_name", TypeId::STRING}});
    auto table = std::make_unique<Table>("region", std::move(schema));
    for (int i = 0; i < 5; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_string(1, kRegionNames[i]);
    }
    return table;
}

// nation 表：25 行
// n_nationkey INT64, n_name STRING, n_regionkey INT64
inline std::unique_ptr<Table> make_nation_table() {
    static const char* kNationNames[] = {
        "ALGERIA", "ARGENTINA", "BRAZIL", "CANADA", "EGYPT",
        "ETHIOPIA", "FRANCE", "GERMANY", "INDIA", "INDONESIA",
        "IRAN", "IRAQ", "JAPAN", "JORDAN", "KENYA",
        "MOROCCO", "MOZAMBIQUE", "PERU", "CHINA", "ROMANIA",
        "SAUDI ARABIA", "VIETNAM", "RUSSIA", "UNITED KINGDOM", "UNITED STATES"
    };
    Schema schema({{"n_nationkey", TypeId::INT64},
                   {"n_name", TypeId::STRING},
                   {"n_regionkey", TypeId::INT64}});
    auto table = std::make_unique<Table>("nation", std::move(schema));
    for (int i = 0; i < 25; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_string(1, kNationNames[i]);
        c->append_int64(2, i / 5);  // 每 5 个 nation 属于一个 region
    }
    return table;
}

// customer 表：customer_count 行
// c_custkey INT64, c_name STRING, c_nationkey INT64
inline std::unique_ptr<Table> make_customer_table(int customer_count = 100'000) {
    Schema schema({{"c_custkey", TypeId::INT64},
                   {"c_name", TypeId::STRING},
                   {"c_nationkey", TypeId::INT64}});
    auto table = std::make_unique<Table>("customer", std::move(schema));
    uint64_t rng = 42;
    for (int i = 1; i <= customer_count; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);
        c->append_string(1, "Customer#" + std::to_string(i));
        c->append_int64(2, static_cast<int64_t>(lcg_rand(rng, 25)));
    }
    return table;
}

// orders 表：order_count 行
// o_orderkey INT64, o_custkey INT64, o_totalprice INT64, o_orderdate INT64
inline std::unique_ptr<Table> make_orders_table(int order_count = 1'000'000,
                                                int customer_count = 100'000) {
    Schema schema({{"o_orderkey", TypeId::INT64},
                   {"o_custkey", TypeId::INT64},
                   {"o_totalprice", TypeId::INT64},
                   {"o_orderdate", TypeId::INT64}});
    auto table = std::make_unique<Table>("orders", std::move(schema));
    uint64_t rng = 12345;
    for (int i = 1; i <= order_count; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, i);                                       // o_orderkey
        c->append_int64(1, 1 + static_cast<int64_t>(lcg_rand(rng, customer_count)));  // o_custkey
        c->append_int64(2, 100 + static_cast<int64_t>(lcg_rand(rng, 9901)));  // [100, 10000]
        c->append_int64(3, 8000 + static_cast<int64_t>(lcg_rand(rng, 6000)));  // epoch days
    }
    return table;
}

// lineitem 表：lineitem_count 行
// l_orderkey INT64, l_linenumber INT64, l_quantity INT64,
// l_extendedprice INT64, l_returnflag INT64, l_linestatus INT64
inline std::unique_ptr<Table> make_lineitem_table(int lineitem_count = 4'000'000,
                                                  int order_count = 1'000'000) {
    Schema schema({{"l_orderkey", TypeId::INT64},
                   {"l_linenumber", TypeId::INT64},
                   {"l_quantity", TypeId::INT64},
                   {"l_extendedprice", TypeId::INT64},
                   {"l_returnflag", TypeId::INT64},
                   {"l_linestatus", TypeId::INT64}});
    auto table = std::make_unique<Table>("lineitem", std::move(schema));
    uint64_t rng = 67890;
    for (int i = 0; i < lineitem_count; i++) {
        Chunk* c = table->current_chunk();
        c->append_int64(0, 1 + static_cast<int64_t>(lcg_rand(rng, order_count)));  // l_orderkey
        c->append_int64(1, 1 + static_cast<int64_t>(lcg_rand(rng, 4)));            // l_linenumber [1,4]
        c->append_int64(2, 1 + static_cast<int64_t>(lcg_rand(rng, 50)));           // l_quantity [1,50]
        c->append_int64(3, 100 + static_cast<int64_t>(lcg_rand(rng, 9901)));       // l_extendedprice [100,10000]
        c->append_int64(4, static_cast<int64_t>(lcg_rand(rng, 10) == 0 ? 1 : 0));  // 10% R, 90% N
        c->append_int64(5, static_cast<int64_t>(lcg_rand(rng, 2)));                // 50% O, 50% F
    }
    return table;
}

// 一次性生成全部 5 张表并注册到 catalog
inline void load_all_tables(Catalog& catalog, const ScaleFactors& sf = ScaleFactors{}) {
    catalog.add_table(make_region_table());
    catalog.add_table(make_nation_table());
    catalog.add_table(make_customer_table(sf.customer_count));
    catalog.add_table(make_orders_table(sf.order_count, sf.customer_count));
    catalog.add_table(make_lineitem_table(sf.lineitem_count, sf.order_count));
}

}  // namespace tpch
}  // namespace lightningdb
