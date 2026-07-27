#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "executor/operator/operator.h"
#include "sql/plan/logical_plan.h"

namespace lightningdb {

// Hash Join 算子：经典 build/probe 两阶段。
//
// 设计说明：
//   - left  = 探测侧（probe，SQL 左表，通常是大表）
//   - right = 构建侧（build，SQL 右表，通常是小表）
//   - Build 阶段：从 right 拉取所有 batch，按 right_key 建 hash 表
//   - Probe 阶段：从 left 拉取 batch，对每行查 hash 表，命中则拼接输出
//   - INNER JOIN：未命中跳过
//   - LEFT JOIN：未命中输出 (left_row, NULL_right)
//
// 这与 spec 的"Build：右表（小表）建 hash 表 / Probe：左表（大表）逐行查 hash 表"一致。
//
// M6 限制：
//   - join key 只支持 INT64（INT32 会自动提升）
//   - 只支持 INNER / LEFT JOIN
//   - NULL 用 sentinel 值表示（INT64_MIN / INT32_MIN / NaN / 空串）
class HashJoinOperator : public Operator {
public:
    HashJoinOperator(std::unique_ptr<Operator> left,    // 探测侧（SQL 左表）
                     std::unique_ptr<Operator> right,   // 构建侧（SQL 右表）
                     std::string left_key,              // 左表 join key 列名
                     std::string right_key,             // 右表 join key 列名
                     std::string join_type,             // "inner" / "left"
                     Schema output_schema);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

private:
    std::unique_ptr<Operator> left_;   // 探测侧
    std::unique_ptr<Operator> right_;  // 构建侧
    std::string left_key_;
    std::string right_key_;
    std::string join_type_;  // "inner" / "left"
    Schema output_schema_;

    // Build 阶段：hash 表中记录每行在 right_batches_ 中的位置
    struct RowRef {
        size_t batch_idx;  // 在 right_batches_ 中的下标
        size_t row_idx;     // 在该 batch 中的行号
    };
    // key: join_key 的值（int64）→ 该 key 在 right 表中的所有行
    std::unordered_multimap<int64_t, RowRef> hash_table_;

    // Build 阶段缓存的 right 数据，用于输出时拼装匹配行
    std::vector<Batch> right_batches_;

    // Probe 状态
    bool build_done_ = false;
    bool left_exhausted_ = false;

    // 输出缓冲区：攒满一批后 flush
    std::vector<std::unique_ptr<Column>> output_cols_;
    size_t output_row_count_ = 0;
    // 单批最大行数，超过则 flush
    static constexpr size_t kOutputBatchSize = 65536;

    // 执行 build 阶段：拉取 right 所有 batch 并建 hash 表
    void build_phase();

    // 初始化输出缓冲列（按 output_schema_ 类型创建空列）
    void init_output_cols();

    // 把一行 (left_row, right_row) 追加到输出缓冲
    void append_matched_row(const Batch& left_batch, size_t left_row,
                            const Batch& right_batch, size_t right_row);

    // 把一行 (left_row, NULL_right) 追加到输出缓冲（LEFT JOIN 未命中）
    void append_left_only_row(const Batch& left_batch, size_t left_row);

    // 把当前缓冲区的数据打包成 Batch 返回，并重置缓冲区
    Batch flush_output();
};

}  // namespace lightningdb
