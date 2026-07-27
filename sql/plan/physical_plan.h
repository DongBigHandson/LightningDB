#pragma once

#include "sql/plan/logical_plan.h"

#include <memory>
#include <string>

namespace lightningdb {

// 物理算子类型：M4 执行引擎会根据 LogicalPlan 选择具体的物理算子
// M3 阶段只定义枚举，实现留到 M4
enum class PhysicalOpType {
    CPU_SCAN,
    GPU_SCAN,
    CPU_FILTER,
    GPU_FILTER,
    CPU_PROJECT,
    HASH_JOIN_CPU,
    HASH_JOIN_GPU,
    HASH_AGGREGATE_CPU,
    HASH_AGGREGATE_GPU,
    SORT_CPU,
    LIMIT
};

inline const char* physical_op_name(PhysicalOpType t) {
    switch (t) {
        case PhysicalOpType::CPU_SCAN:          return "CPU_SCAN";
        case PhysicalOpType::GPU_SCAN:          return "GPU_SCAN";
        case PhysicalOpType::CPU_FILTER:        return "CPU_FILTER";
        case PhysicalOpType::GPU_FILTER:        return "GPU_FILTER";
        case PhysicalOpType::CPU_PROJECT:        return "CPU_PROJECT";
        case PhysicalOpType::HASH_JOIN_CPU:     return "HASH_JOIN_CPU";
        case PhysicalOpType::HASH_JOIN_GPU:     return "HASH_JOIN_GPU";
        case PhysicalOpType::HASH_AGGREGATE_CPU: return "HASH_AGGREGATE_CPU";
        case PhysicalOpType::HASH_AGGREGATE_GPU: return "HASH_AGGREGATE_GPU";
        case PhysicalOpType::SORT_CPU:          return "SORT_CPU";
        case PhysicalOpType::LIMIT:             return "LIMIT";
    }
    return "UNKNOWN";
}

// 物理计划节点：M3 阶段是 LogicalPlan 的薄包装
// M4 会扩展为包含具体执行参数（batch size、GPU stream 等）的节点
struct PhysicalPlanNode {
    PhysicalOpType op_type = PhysicalOpType::CPU_SCAN;

    // 直接复用 LogicalPlan 的字段（M3 暂时和 LogicalPlan 一样）
    std::string table_name;
    std::unique_ptr<Expr> predicate;
    std::vector<std::unique_ptr<Expr>> projections;
    std::vector<std::unique_ptr<Expr>> group_by;
    std::vector<std::unique_ptr<Expr>> aggregates;
    std::string join_type;
    std::unique_ptr<Expr> join_cond;
    std::vector<std::unique_ptr<Expr>> sort_keys;
    int64_t limit = -1;
    std::vector<std::unique_ptr<PhysicalPlanNode>> children;

    PhysicalPlanNode() = default;
    explicit PhysicalPlanNode(PhysicalOpType t) : op_type(t) {}

    // M3 阶段 PhysicalPlan 不做实际使用，to_string 留到 M4 实现
};

}  // namespace lightningdb
