#pragma once

#include <climits>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "executor/expr/expr.h"
#include "executor/operator/operator.h"
#include "storage/table/schema.h"

namespace lightningdb {

// 聚合函数类型枚举（device 友好）
enum class AggFunc {
    SUM,
    COUNT,
    AVG,
    MIN,
    MAX
};

// 返回 AggFunc 的可读名称（用于调试 / 输出列名）
inline const char* agg_func_name(AggFunc f) {
    switch (f) {
        case AggFunc::SUM:   return "SUM";
        case AggFunc::COUNT: return "COUNT";
        case AggFunc::AVG:   return "AVG";
        case AggFunc::MIN:   return "MIN";
        case AggFunc::MAX:   return "MAX";
    }
    return "UNKNOWN";
}

// 聚合函数的数字编码（device 端 kernel 使用）
// 与 AggFunc 枚举顺序保持一致
inline int agg_func_kind(AggFunc f) {
    return static_cast<int>(f);
}

// 把字符串函数名转成 AggFunc，未知函数抛异常
inline AggFunc parse_agg_func(const std::string& name) {
    if (name == "SUM" || name == "sum")   return AggFunc::SUM;
    if (name == "COUNT" || name == "count") return AggFunc::COUNT;
    if (name == "AVG" || name == "avg")   return AggFunc::AVG;
    if (name == "MIN" || name == "min")   return AggFunc::MIN;
    if (name == "MAX" || name == "max")   return AggFunc::MAX;
    throw std::runtime_error("unknown aggregate function: " + name);
}

// 每个 group 每个 agg func 维护一份 AggState
struct AggState {
    int64_t count = 0;       // COUNT / AVG
    int64_t sum_i64 = 0;     // SUM (int64 输入累加)
    double sum_dbl = 0.0;    // AVG (输入按 double 累加，避免精度损失)
    int64_t min = INT64_MAX;
    int64_t max = INT64_MIN;
    bool has_value = false;  // 是否已收到至少一个值（MIN/MAX 初始化判断）
};

// CPU Aggregation 算子：hash-based group-by + SUM/COUNT/AVG/MIN/MAX
//
// M8 简化：
//   - GROUP BY 只支持单列 INT64（多列抛异常）
//   - 聚合函数参数只支持 INT64 列（COUNT(*) 不读参数列）
//   - 不支持 NULL（假设所有值非 NULL）
//   - COUNT(*) 与 COUNT(col) 行为一致（不区分 NULL）
//   - AVG = SUM / COUNT，最后输出时计算
class AggOperator : public Operator {
public:
    AggOperator(std::unique_ptr<Operator> child,
                std::vector<std::unique_ptr<Expr>> group_by_exprs,
                std::vector<AggFunc> agg_funcs,
                std::vector<std::unique_ptr<Expr>> agg_args,
                Schema output_schema);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

private:
    std::unique_ptr<Operator> child_;
    std::vector<std::unique_ptr<Expr>> group_by_exprs_;
    std::vector<AggFunc> agg_funcs_;
    std::vector<std::unique_ptr<Expr>> agg_args_;
    Schema output_schema_;

    // hash table: group_key -> 每个 agg func 的状态向量
    std::unordered_map<int64_t, std::vector<AggState>> hash_table_;
    // 保留 group 插入顺序，便于稳定输出（测试可重现）
    std::vector<int64_t> group_order_;

    bool done_ = false;

    // 从 child 拉取所有 batch 并完成聚合
    void consume_all();
};

}  // namespace lightningdb
