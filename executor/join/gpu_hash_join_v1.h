#pragma once

#include <memory>
#include <string>
#include <vector>
#include "executor/operator/operator.h"

namespace lightningdb {

// GPU Hash Join V1：基础版（global memory probe）
//
// 算法：
//   1. Build 阶段：从 right child 拉取所有 batch 到 CPU，提取 right_key 列，
//      拷到 GPU，在 GPU 上构建开放寻址 + 分离链式 hash 表。
//   2. Probe 阶段（每 left batch）：
//      a. 提取 left_key 列，拷到 GPU
//      b. count kernel：统计每个 probe 行的匹配数（atomicAdd 到全局 counter）
//      c. 分配输出 buffer
//      d. write kernel：重新探测，写入 (left_idx, right_idx) pair
//   3. Output 阶段：把 pairs 拷回 CPU，从原始 batch 拼装输出 Batch
//
// 支持 INNER / LEFT JOIN，支持一对多匹配（build side 重复 key）。
//
// V1 与 V2 的区别：V1 的 probe kernel 直接访问 global memory；
// V2 把 hash table 加载到 shared memory 后再 probe（适合小 hash table）。
class GpuHashJoinV1 : public Operator {
public:
    GpuHashJoinV1(std::unique_ptr<Operator> left,    // 探测侧（大表）
                 std::unique_ptr<Operator> right,    // 构建侧（小表）
                 std::string left_key,
                 std::string right_key,
                 std::string join_type,              // "inner" / "left"
                 Schema output_schema);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

private:
    std::unique_ptr<Operator> left_;
    std::unique_ptr<Operator> right_;
    std::string left_key_;
    std::string right_key_;
    std::string join_type_;  // "inner" / "left"
    Schema output_schema_;

    // Build 阶段缓存
    std::vector<Batch> right_batches_;       // 所有 right batch（CPU）
    std::vector<int64_t> build_keys_;        // flatten 后的 right_key 列
    std::vector<size_t> right_row_offsets_;  // 每个 batch 的起始行号（用于 right_idx → batch/row 映射）

    // GPU 端 hash table（build 完成后有效）
    void* dev_slots_ = nullptr;        // HashSlot* (device)
    void* dev_build_next_ = nullptr;   // int32_t* (device)
    size_t num_slots_ = 0;
    size_t num_build_ = 0;
    bool build_done_ = false;
    bool left_exhausted_ = false;

    // 输出缓冲配置
    static constexpr size_t kOutputBatchSize = 65536;

    // 执行 build 阶段
    void build_phase();

    // 从 Column 提取 int64 数组（INT32/INT64/FLOAT/DOUBLE 都提升为 INT64）
    // NULL 值转换为 kEmptyKey（INT64_MIN）
    static std::vector<int64_t> extract_int64_keys(const Batch& batch,
                                                    const std::string& key_name);

    // 把 right_idx 映射到 (batch_idx, local_row)
    void map_right_idx(int64_t right_idx, size_t& batch_idx, size_t& local_row) const;

    // 释放 GPU 资源
    void free_gpu_resources();

    // flush 输出辅助：把缓冲区打包成 Batch 返回
    Batch flush_output(std::vector<std::unique_ptr<Column>> output_cols,
                      size_t output_row_count);
};

}  // namespace lightningdb
