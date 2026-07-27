#pragma once

#include <cstddef>
#include <string>
#include "sql/plan/logical_plan.h"

namespace lightningdb {

class Catalog;

// 查询代价估算结果
//
// 字段说明：
//   estimated_rows - 估算的输出行数（递归估算整棵 plan tree）
//   prefer_gpu     - cost model 建议是否使用 GPU（基于行数阈值）
//   reason         - 决策理由（可读字符串，便于测试 / 调试）
//   join_swapped   - JOIN 是否交换了左右子树（小表放 build side）
struct CostEstimate {
    size_t estimated_rows = 0;
    bool prefer_gpu = false;
    std::string reason;
    bool join_swapped = false;
};

// 简化版 cost model：根据数据量估算 CPU/GPU 路径选择
//
// M9 spec 规则：
//   - 数据量 < 10万行 → CPU（GPU launch overhead 不划算）
//   - 数据量 ≥ 10万行 → GPU
//   - Join 时小表自动作为 build side（right child）
//
// 行数估算策略（spec 指定的最简实现）：
//   - SCAN：从 catalog 取 table.row_count()
//   - FILTER：input_rows * 0.1（10% 选择性）
//   - JOIN：left_rows（假设 1:1 join）
//   - AGGREGATE：sqrt(input_rows)（经验值）
//   - PROJECT / SORT：不改变行数
//   - LIMIT：min(limit, input_rows)
class CostModel {
public:
    explicit CostModel(Catalog* catalog);

    // 估算 LogicalPlan 的执行代价与输出行数
    CostEstimate estimate(const LogicalPlanNode& plan);

    // 估算某子树的输出行数（公开，供 Executor 做 join swap 决策）
    size_t estimate_rows(const LogicalPlanNode& plan);

private:
    Catalog* catalog_;

    // 取表的大致行数（表不存在返回 0）
    size_t get_table_row_count(const std::string& table_name);

    // 各算子输出行数估算
    size_t estimate_scan_rows(const LogicalPlanNode& plan);
    size_t estimate_filter_rows(const LogicalPlanNode& plan, size_t input_rows);
    size_t estimate_join_rows(const LogicalPlanNode& plan,
                              size_t left_rows, size_t right_rows);
    size_t estimate_agg_rows(const LogicalPlanNode& plan, size_t input_rows);
};

}  // namespace lightningdb
