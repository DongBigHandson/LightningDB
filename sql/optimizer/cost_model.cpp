// M9 简化查询优化器：cost model 实现
//
// 根据数据量估算查询的输出行数，并据此建议 CPU/GPU 路径。
// 估算不需要精确，只要能区分小表 / 大表即可（spec 原话）。

#include "sql/optimizer/cost_model.h"

#include <cmath>
#include <sstream>

#include "storage/catalog/catalog.h"
#include "storage/table/table.h"

namespace lightningdb {

// CPU/GPU 切换阈值：10 万行
// 小于该阈值选 CPU（GPU launch overhead 不划算），否则选 GPU
static constexpr size_t kGpuThreshold = 100000;

CostModel::CostModel(Catalog* catalog) : catalog_(catalog) {}

size_t CostModel::get_table_row_count(const std::string& table_name) {
    if (!catalog_) return 0;
    Table* t = catalog_->get_table(table_name);
    if (!t) return 0;
    return t->row_count();
}

size_t CostModel::estimate_scan_rows(const LogicalPlanNode& plan) {
    return get_table_row_count(plan.table_name);
}

size_t CostModel::estimate_filter_rows(const LogicalPlanNode& /*plan*/,
                                       size_t input_rows) {
    // 假设 10% 选择性（spec 指定）
    return input_rows / 10;
}

size_t CostModel::estimate_join_rows(const LogicalPlanNode& /*plan*/,
                                     size_t left_rows, size_t right_rows) {
    // 假设 1:1 join，输出 ≈ 左表行数（spec 指定）
    // 至少返回 1 避免 0 行误判（空表 join 仍可能走 CPU）
    (void)right_rows;
    return left_rows > 0 ? left_rows : 1;
}

size_t CostModel::estimate_agg_rows(const LogicalPlanNode& /*plan*/,
                                    size_t input_rows) {
    // 经验值：group 数 ≈ sqrt(input_rows)（spec 指定）
    if (input_rows == 0) return 0;
    size_t g = static_cast<size_t>(std::sqrt(static_cast<double>(input_rows)));
    return g > 0 ? g : 1;
}

size_t CostModel::estimate_rows(const LogicalPlanNode& plan) {
    switch (plan.op_type) {
        case LogicalOpType::SCAN:
            return estimate_scan_rows(plan);
        case LogicalOpType::FILTER:
            if (plan.children.empty()) return 0;
            return estimate_filter_rows(plan, estimate_rows(*plan.children[0]));
        case LogicalOpType::PROJECT:
            // PROJECT 不改变行数
            if (plan.children.empty()) return 0;
            return estimate_rows(*plan.children[0]);
        case LogicalOpType::AGGREGATE:
            if (plan.children.empty()) return 0;
            return estimate_agg_rows(plan, estimate_rows(*plan.children[0]));
        case LogicalOpType::JOIN:
            if (plan.children.size() < 2) return 0;
            return estimate_join_rows(plan,
                                      estimate_rows(*plan.children[0]),
                                      estimate_rows(*plan.children[1]));
        case LogicalOpType::SORT:
            // SORT 不改变行数
            return plan.children.empty() ? 0 : estimate_rows(*plan.children[0]);
        case LogicalOpType::LIMIT:
            if (plan.children.empty()) return 0;
            if (plan.limit >= 0) {
                size_t in = estimate_rows(*plan.children[0]);
                size_t lim = static_cast<size_t>(plan.limit);
                return lim < in ? lim : in;
            }
            return estimate_rows(*plan.children[0]);
        case LogicalOpType::CREATE_TABLE:
            // DDL 不参与查询行数估算
            return 0;
    }
    return 0;
}

CostEstimate CostModel::estimate(const LogicalPlanNode& plan) {
    CostEstimate est;
    est.estimated_rows = estimate_rows(plan);
    est.prefer_gpu = est.estimated_rows >= kGpuThreshold;

    std::ostringstream oss;
    oss << "estimated_rows=" << est.estimated_rows
        << ", threshold=" << kGpuThreshold
        << ", prefer_gpu=" << (est.prefer_gpu ? "true" : "false")
        << (est.prefer_gpu ? " (>= threshold, use GPU)"
                           : " (< threshold, use CPU)");
    est.reason = oss.str();
    return est;
}

}  // namespace lightningdb
