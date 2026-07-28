#pragma once

#include <memory>
#include <string>
#include <vector>
#include "executor/operator/operator.h"

namespace lightningdb {

// V2 优化阈值：hash table 最大 slot 数（约 96KB shared memory）
// 超过此值时 V2 fallback 到 V1
constexpr size_t kV2MaxSharedSlots = 8000;  // 8000 * 12 bytes ≈ 96KB

// Task 1 (gpu-comprehensive-expansion): Radix Partition 阈值
// build_size > 1M 行时启用 Radix Partition 路径（按 hash 高 8 位分 256 区，
// 逐分区 Build+Probe，提升 cache 命中率）。
constexpr size_t kRadixPartitionThreshold = 1'000'000;  // 1M 行
constexpr int kRadixNumPartitions = 256;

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

    // Task 1: Radix Partition 状态（build_size > kRadixPartitionThreshold 时启用）
    bool use_radix_partition_ = false;

    // 分区后的 build 数据（device）
    void* dev_radix_build_keys_ = nullptr;   // int64_t*：分区后的 build keys
    void* dev_radix_build_idx_ = nullptr;     // int64_t*：分区后的 build 原始行索引
    void* dev_radix_build_offsets_ = nullptr; // int[257]：每分区 build 起始偏移

    // 逐分区 hash 表（device，连续存放，通过 offsets 定位）
    void* dev_part_slots_ = nullptr;          // HashSlot*：所有分区 slot 连续
    void* dev_part_build_next_ = nullptr;     // int32_t*：所有分区 build_next 连续
    void* dev_slot_offsets_ = nullptr;        // int[257]：每分区 slot 偏移
    void* dev_num_slots_per_ = nullptr;       // int[256]：每分区 slot 数

    // host 端偏移（用于 launch 参数计算）
    std::vector<int> host_build_offsets_;     // [257]
    std::vector<int> host_slot_offsets_;      // [257]
    std::vector<int> host_num_slots_per_;     // [256]
    int radix_total_slots_ = 0;               // dev_part_slots_ 总 slot 数

    static constexpr size_t kOutputBatchSize = 65536;

    void build_phase();

    // Task 1: Radix Partition 路径的 build 阶段（分区 + 逐分区建 hash 表）
    void build_phase_radix(const int64_t* dev_build_keys);

    // Task 1: Radix Partition 路径的 probe（处理一个 left batch）
    // 返回匹配的 (left_idx, right_idx) 对，left_idx/right_idx 为全局行索引
    void probe_radix(const int64_t* probe_keys, size_t num_probe,
                     std::vector<int64_t>& out_left_idx,
                     std::vector<int64_t>& out_right_idx);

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
