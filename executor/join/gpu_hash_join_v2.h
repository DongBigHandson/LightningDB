#pragma once

#include <memory>
#include <string>
#include <vector>
#include "executor/operator/operator.h"

namespace lightningdb {

// V2 优化阈值：hash table 最大 slot 数（约 96KB shared memory）
// 超过此值时 V2 fallback 到 V1
constexpr size_t kV2MaxSharedSlots = 8000;  // 8000 * 12 bytes ≈ 96KB

// GPU Hash Join V2：Shared Memory 优化版
//
// 与 V1 的区别：
//   - 当 hash table 适合 shared memory 时（num_slots ≤ kV2MaxSharedSlots），
//     probe kernel 先把 hash table 协作加载到 shared memory，再 probe
//   - 减少 global memory 访问延迟，提高 probe throughput
//   - 当 hash table 太大时，fallback 到 V1 的 global memory probe
//
// 优化阈值：
//   - kV2MaxSharedSlots = 8000（约 96KB shared memory）
//   - 需 opt-in 动态 shared memory（cudaFuncSetAttribute）
//   - build_size ≤ 4000 rows 时启用 shared memory 优化
//
// 其他逻辑（build 阶段、输出组装）与 V1 一致。
class GpuHashJoinV2 : public Operator {
public:
    GpuHashJoinV2(std::unique_ptr<Operator> left,
                 std::unique_ptr<Operator> right,
                 std::string left_key,
                 std::string right_key,
                 std::string join_type,
                 Schema output_schema);

    Batch next() override;
    void reset() override;
    const Schema& output_schema() const override { return output_schema_; }

private:
    std::unique_ptr<Operator> left_;
    std::unique_ptr<Operator> right_;
    std::string left_key_;
    std::string right_key_;
    std::string join_type_;
    Schema output_schema_;

    // Build 阶段缓存
    std::vector<Batch> right_batches_;
    std::vector<int64_t> build_keys_;
    std::vector<size_t> right_row_offsets_;

    // GPU 端 hash table
    void* dev_slots_ = nullptr;
    void* dev_build_next_ = nullptr;
    size_t num_slots_ = 0;
    size_t num_build_ = 0;
    bool build_done_ = false;
    bool left_exhausted_ = false;

    // V2 是否启用 shared memory 优化（运行时根据 num_slots 决定）
    bool use_shared_memory_ = false;

    static constexpr size_t kOutputBatchSize = 65536;

    void build_phase();

    // 判断是否应该使用 shared memory 优化
    bool should_use_shared_memory() const {
        return num_slots_ > 0 && num_slots_ <= kV2MaxSharedSlots;
    }

    // 从 Column 提取 int64 数组
    static std::vector<int64_t> extract_int64_keys(const Batch& batch,
                                                    const std::string& key_name);

    void map_right_idx(int64_t right_idx, size_t& batch_idx, size_t& local_row) const;

    void free_gpu_resources();

    // flush 输出辅助：把缓冲区打包成 Batch 返回
    Batch flush_output(std::vector<std::unique_ptr<Column>> output_cols,
                      size_t output_row_count);
};

}  // namespace lightningdb
