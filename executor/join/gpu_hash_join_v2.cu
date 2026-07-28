#include "executor/join/gpu_hash_join_v2.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#include <cuda_runtime.h>

#include "gpu/kernels/hash_join_common.cuh"
#include "gpu/kernels/hash_join_v2.cuh"
#include "gpu/memory/gpu_buffer.cuh"
#include "gpu/kernels/radix_partition_kernels.cuh"
#include "gpu/memory/gpu_column.cuh"
#include "storage/column/column.h"
#include "storage/table/schema.h"

namespace lightningdb {

namespace {

// 与 V1 相同的辅助函数（重复代码以保持 V1/V2 独立可编译）

int64_t column_as_int(const Column* col, size_t row) {
    switch (col->type()) {
        case TypeId::INT32:  return static_cast<int64_t>(static_cast<const Int32Column*>(col)->get(row));
        case TypeId::INT64:  return static_cast<const Int64Column*>(col)->get(row);
        case TypeId::FLOAT:  return static_cast<int64_t>(static_cast<const FloatColumn*>(col)->get(row));
        case TypeId::DOUBLE: return static_cast<int64_t>(static_cast<const DoubleColumn*>(col)->get(row));
        case TypeId::STRING:
            throw std::runtime_error("GpuHashJoinV2: STRING column cannot be used as join key");
    }
    throw std::runtime_error("column_as_int: unknown type");
}

void copy_value(Column& dst, const Column* src, size_t row) {
    switch (src->type()) {
        case TypeId::INT32:
            static_cast<Int32Column&>(dst).append(static_cast<const Int32Column*>(src)->get(row));
            break;
        case TypeId::INT64:
            static_cast<Int64Column&>(dst).append(static_cast<const Int64Column*>(src)->get(row));
            break;
        case TypeId::FLOAT:
            static_cast<FloatColumn&>(dst).append(static_cast<const FloatColumn*>(src)->get(row));
            break;
        case TypeId::DOUBLE:
            static_cast<DoubleColumn&>(dst).append(static_cast<const DoubleColumn*>(src)->get(row));
            break;
        case TypeId::STRING:
            static_cast<StringColumn&>(dst).append(static_cast<const StringColumn*>(src)->get_value(row));
            break;
    }
}

void append_null(Column& dst) {
    switch (dst.type()) {
        case TypeId::INT32:
            static_cast<Int32Column&>(dst).append(std::numeric_limits<int32_t>::min());
            break;
        case TypeId::INT64:
            static_cast<Int64Column&>(dst).append(std::numeric_limits<int64_t>::min());
            break;
        case TypeId::FLOAT:
            static_cast<FloatColumn&>(dst).append(std::numeric_limits<float>::quiet_NaN());
            break;
        case TypeId::DOUBLE:
            static_cast<DoubleColumn&>(dst).append(std::numeric_limits<double>::quiet_NaN());
            break;
        case TypeId::STRING:
            static_cast<StringColumn&>(dst).append(std::string{});
            break;
    }
}

}  // namespace

// ===================== 构造与 Build 阶段 =====================

GpuHashJoinV2::GpuHashJoinV2(std::unique_ptr<Operator> left,
                             std::unique_ptr<Operator> right,
                             std::string left_key,
                             std::string right_key,
                             std::string join_type,
                             Schema output_schema)
    : left_(std::move(left)),
      right_(std::move(right)),
      left_key_(std::move(left_key)),
      right_key_(std::move(right_key)),
      join_type_(std::move(join_type)),
      output_schema_(std::move(output_schema)) {}

void GpuHashJoinV2::build_phase() {
    // 1. 从 right child 拉取所有 batch 到 CPU
    size_t total_rows = 0;
    while (true) {
        Batch b = right_->next();
        if (b.empty()) break;

        int key_idx = b.schema.find_column(right_key_);
        if (key_idx < 0) {
            throw std::runtime_error("GpuHashJoinV2: right key column not found: " + right_key_);
        }
        right_row_offsets_.push_back(total_rows);
        total_rows += b.num_rows;
        right_batches_.push_back(std::move(b));
    }

    num_build_ = total_rows;
    if (num_build_ == 0) {
        build_done_ = true;
        return;
    }

    // 2. 提取所有 build key
    build_keys_.reserve(num_build_);
    for (const auto& b : right_batches_) {
        int key_idx = b.schema.find_column(right_key_);
        for (size_t i = 0; i < b.num_rows; i++) {
            int64_t key = column_as_int(b.columns[key_idx], i);
            build_keys_.push_back(key);
        }
    }

    // 3. 拷贝 build_keys 到 GPU
    GpuBuffer<int64_t> dev_build_keys(num_build_);
    dev_build_keys.copy_from_host(build_keys_.data(), num_build_);

    // Task 1: 大数据量走 Radix Partition 路径（build_size > 1M）
    // 按 hash 高 8 位分 256 区，逐分区 Build+Probe，提升 cache 命中率
    if (num_build_ > kRadixPartitionThreshold) {
        use_radix_partition_ = true;
        build_phase_radix(dev_build_keys.data());
        build_done_ = true;
        return;
    }

    // 4. 分配 hash table
    num_slots_ = num_build_ * 2;
    if (num_slots_ < 2) num_slots_ = 2;

    std::vector<HashSlot> host_slots(num_slots_);
    for (auto& s : host_slots) {
        s.key = kEmptyKey;
        s.head = -1;
    }
    cudaMalloc(&dev_slots_, num_slots_ * sizeof(HashSlot));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(dev_slots_, host_slots.data(),
              num_slots_ * sizeof(HashSlot), cudaMemcpyHostToDevice);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 5. 分配 build_next 并初始化为 -1
    std::vector<int32_t> host_build_next(num_build_, -1);
    cudaMalloc(&dev_build_next_, num_build_ * sizeof(int32_t));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(dev_build_next_, host_build_next.data(),
              num_build_ * sizeof(int32_t), cudaMemcpyHostToDevice);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 6. 启动 build kernel（与 V1 共用）
    int block_size = 256;
    size_t grid = (num_build_ + block_size - 1) / block_size;
    build_hash_table_kernel<<<grid, block_size>>>(
        dev_build_keys.data(), num_build_,
        static_cast<HashSlot*>(dev_slots_),
        static_cast<int32_t*>(dev_build_next_),
        num_slots_);
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 7. 判断是否启用 shared memory 优化
    use_shared_memory_ = should_use_shared_memory();

    build_done_ = true;
}

// ===================== Task 1: Radix Partition Build 阶段 =====================

void GpuHashJoinV2::build_phase_radix(const int64_t* dev_build_keys) {
    int n = static_cast<int>(num_build_);
    int np = kRadixNumPartitions;

    // 1. build 原始行索引 0..n-1（作为 partition 的 value，后续用于 remap 回全局行号）
    std::vector<int64_t> host_build_idx(n);
    for (int i = 0; i < n; i++) host_build_idx[i] = i;
    GpuBuffer<int64_t> dev_build_values(n);
    dev_build_values.copy_from_host(host_build_idx.data(), n);

    // 2. 分配分区输出 buffer
    int64_t* d_part_keys = nullptr;
    int64_t* d_part_idx = nullptr;
    int* d_part_offsets = nullptr;
    cudaMalloc(&d_part_keys, n * sizeof(int64_t));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMalloc(&d_part_idx, n * sizeof(int64_t));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMalloc(&d_part_offsets, (np + 1) * sizeof(int));
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 3. radix partition：得到分区后的 keys / 原始行索引 / 分区偏移
    host_build_offsets_ = radix_partition(
        dev_build_keys, dev_build_values.data(), n,
        d_part_keys, d_part_idx, d_part_offsets, np);

    dev_radix_build_keys_ = d_part_keys;
    dev_radix_build_idx_ = d_part_idx;
    dev_radix_build_offsets_ = d_part_offsets;

    // 4. 计算每分区 hash 表 slot 数 + slot 偏移（50% 负载因子，最少 2 slot）
    host_num_slots_per_.resize(np);
    host_slot_offsets_.assign(np + 1, 0);
    int total_slots = 0;
    for (int i = 0; i < np; i++) {
        int build_size_i = host_build_offsets_[i + 1] - host_build_offsets_[i];
        int slots_i = build_size_i * 2;
        if (slots_i < 2) slots_i = 2;
        host_num_slots_per_[i] = slots_i;
        host_slot_offsets_[i] = total_slots;
        total_slots += slots_i;
    }
    host_slot_offsets_[np] = total_slots;
    radix_total_slots_ = total_slots;

    // 5. 分配并初始化全局 slot 数组（所有分区连续存放）
    std::vector<HashSlot> host_slots(total_slots);
    for (auto& s : host_slots) { s.key = kEmptyKey; s.head = -1; }
    cudaMalloc(&dev_part_slots_, total_slots * sizeof(HashSlot));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(dev_part_slots_, host_slots.data(),
               total_slots * sizeof(HashSlot), cudaMemcpyHostToDevice);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 6. 分配并初始化 build_next 数组（所有分区连续，按 build 偏移定位）
    std::vector<int32_t> host_build_next(n, -1);
    cudaMalloc(&dev_part_build_next_, n * sizeof(int32_t));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(dev_part_build_next_, host_build_next.data(),
               n * sizeof(int32_t), cudaMemcpyHostToDevice);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 7. 拷贝 slot_offsets / num_slots_per 到 device（probe kernel 需要）
    cudaMalloc(&dev_slot_offsets_, (np + 1) * sizeof(int));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(dev_slot_offsets_, host_slot_offsets_.data(),
               (np + 1) * sizeof(int), cudaMemcpyHostToDevice);
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMalloc(&dev_num_slots_per_, np * sizeof(int));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(dev_num_slots_per_, host_num_slots_per_.data(),
               np * sizeof(int), cudaMemcpyHostToDevice);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 8. 逐分区 build hash table（串行 launch，每分区一次 build_hash_table_kernel）
    //    每个分区独立使用自己的 slot 范围和 build_next 范围
    int block_size = 256;
    for (int i = 0; i < np; i++) {
        int build_size_i = host_build_offsets_[i + 1] - host_build_offsets_[i];
        if (build_size_i <= 0) continue;
        int num_slots_i = host_num_slots_per_[i];
        size_t grid = (static_cast<size_t>(build_size_i) + block_size - 1) / block_size;
        build_hash_table_kernel<<<grid, block_size>>>(
            d_part_keys + host_build_offsets_[i],
            static_cast<size_t>(build_size_i),
            static_cast<HashSlot*>(dev_part_slots_) + host_slot_offsets_[i],
            static_cast<int32_t*>(dev_part_build_next_) + host_build_offsets_[i],
            static_cast<size_t>(num_slots_i));
    }
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();
}

// ===================== Task 1: Radix Partition Probe 阶段 =====================

void GpuHashJoinV2::probe_radix(const int64_t* probe_keys, size_t num_probe,
                                 std::vector<int64_t>& out_left_idx,
                                 std::vector<int64_t>& out_right_idx) {
    out_left_idx.clear();
    out_right_idx.clear();
    if (num_probe == 0) return;

    int n = static_cast<int>(num_probe);
    int np = kRadixNumPartitions;
    bool is_left = (join_type_ == "left");

    // 1. probe 原始行索引 0..n-1（partition 后用于 remap 回 left batch 内行号）
    std::vector<int64_t> host_probe_idx(n);
    for (int i = 0; i < n; i++) host_probe_idx[i] = i;
    GpuBuffer<int64_t> dev_probe_keys(n);
    dev_probe_keys.copy_from_host(probe_keys, n);
    GpuBuffer<int64_t> dev_probe_values(n);
    dev_probe_values.copy_from_host(host_probe_idx.data(), n);

    // 2. radix partition probe keys
    GpuBuffer<int64_t> dev_probe_part_keys(n);
    GpuBuffer<int64_t> dev_probe_part_idx(n);
    GpuBuffer<int> dev_probe_offsets(np + 1);
    std::vector<int> host_probe_offsets = radix_partition(
        dev_probe_keys.data(), dev_probe_values.data(), n,
        dev_probe_part_keys.data(), dev_probe_part_idx.data(),
        dev_probe_offsets.data(), np);

    (void)host_probe_offsets;  // offsets 已在 device 上，kernel 内部按 blockIdx 定位

    // 3. 分配 count counter
    size_t* dev_count = nullptr;
    cudaMalloc(&dev_count, sizeof(size_t));
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemsetAsync(dev_count, 0, sizeof(size_t));
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 4. Pass 1: 分区 probe count（grid = num_partitions，每 block 处理一个分区）
    int block_size = 256;
    if (is_left) {
        partitioned_probe_count_kernel<true><<<np, block_size>>>(
            dev_probe_part_keys.data(),
            dev_probe_offsets.data(),
            static_cast<const HashSlot*>(dev_part_slots_),
            static_cast<const int32_t*>(dev_part_build_next_),
            static_cast<const int*>(dev_slot_offsets_),
            static_cast<const int*>(dev_radix_build_offsets_),
            static_cast<const int*>(dev_num_slots_per_),
            np, dev_count);
    } else {
        partitioned_probe_count_kernel<false><<<np, block_size>>>(
            dev_probe_part_keys.data(),
            dev_probe_offsets.data(),
            static_cast<const HashSlot*>(dev_part_slots_),
            static_cast<const int32_t*>(dev_part_build_next_),
            static_cast<const int*>(dev_slot_offsets_),
            static_cast<const int*>(dev_radix_build_offsets_),
            static_cast<const int*>(dev_num_slots_per_),
            np, dev_count);
    }
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    size_t total_count = 0;
    cudaMemcpy(&total_count, dev_count, sizeof(size_t), cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    if (total_count == 0) {
        cudaFree(dev_count);
        return;
    }

    // 5. Pass 2: 分区 probe write（写出全局 left/right 行索引）
    GpuBuffer<int64_t> dev_out_left(total_count);
    GpuBuffer<int64_t> dev_out_right(total_count);
    cudaMemsetAsync(dev_count, 0, sizeof(size_t));

    if (is_left) {
        partitioned_probe_write_kernel<true><<<np, block_size>>>(
            dev_probe_part_keys.data(), dev_probe_part_idx.data(),
            dev_probe_offsets.data(),
            static_cast<const HashSlot*>(dev_part_slots_),
            static_cast<const int32_t*>(dev_part_build_next_),
            static_cast<const int64_t*>(dev_radix_build_idx_),
            static_cast<const int*>(dev_slot_offsets_),
            static_cast<const int*>(dev_radix_build_offsets_),
            static_cast<const int*>(dev_num_slots_per_),
            np, dev_out_left.data(), dev_out_right.data(), dev_count);
    } else {
        partitioned_probe_write_kernel<false><<<np, block_size>>>(
            dev_probe_part_keys.data(), dev_probe_part_idx.data(),
            dev_probe_offsets.data(),
            static_cast<const HashSlot*>(dev_part_slots_),
            static_cast<const int32_t*>(dev_part_build_next_),
            static_cast<const int64_t*>(dev_radix_build_idx_),
            static_cast<const int*>(dev_slot_offsets_),
            static_cast<const int*>(dev_radix_build_offsets_),
            static_cast<const int*>(dev_num_slots_per_),
            np, dev_out_left.data(), dev_out_right.data(), dev_count);
    }
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 6. 拷回 host
    out_left_idx.resize(total_count);
    out_right_idx.resize(total_count);
    dev_out_left.copy_to_host(out_left_idx.data());
    dev_out_right.copy_to_host(out_right_idx.data());
    cudaFree(dev_count);
}

std::vector<int64_t> GpuHashJoinV2::extract_int64_keys(const Batch& batch,
                                                       const std::string& key_name) {
    int key_idx = batch.schema.find_column(key_name);
    if (key_idx < 0) {
        throw std::runtime_error("GpuHashJoinV2: key column not found: " + key_name);
    }
    std::vector<int64_t> keys(batch.num_rows);
    for (size_t i = 0; i < batch.num_rows; i++) {
        keys[i] = column_as_int(batch.columns[key_idx], i);
    }
    return keys;
}

void GpuHashJoinV2::map_right_idx(int64_t right_idx, size_t& batch_idx, size_t& local_row) const {
    size_t idx = static_cast<size_t>(right_idx);
    batch_idx = right_row_offsets_.size() - 1;
    for (size_t i = 0; i < right_row_offsets_.size() - 1; i++) {
        if (idx >= right_row_offsets_[i] && idx < right_row_offsets_[i + 1]) {
            batch_idx = i;
            break;
        }
    }
    if (idx >= right_row_offsets_.back()) {
        batch_idx = right_row_offsets_.size() - 1;
    }
    local_row = idx - right_row_offsets_[batch_idx];
}

void GpuHashJoinV2::free_gpu_resources() {
    if (dev_slots_) {
        cudaFree(dev_slots_);
        dev_slots_ = nullptr;
    }
    if (dev_build_next_) {
        cudaFree(dev_build_next_);
        dev_build_next_ = nullptr;
    }
    num_slots_ = 0;
    num_build_ = 0;

    // Task 1: 释放 Radix Partition 资源
    if (dev_radix_build_keys_) { cudaFree(dev_radix_build_keys_); dev_radix_build_keys_ = nullptr; }
    if (dev_radix_build_idx_) { cudaFree(dev_radix_build_idx_); dev_radix_build_idx_ = nullptr; }
    if (dev_radix_build_offsets_) { cudaFree(dev_radix_build_offsets_); dev_radix_build_offsets_ = nullptr; }
    if (dev_part_slots_) { cudaFree(dev_part_slots_); dev_part_slots_ = nullptr; }
    if (dev_part_build_next_) { cudaFree(dev_part_build_next_); dev_part_build_next_ = nullptr; }
    if (dev_slot_offsets_) { cudaFree(dev_slot_offsets_); dev_slot_offsets_ = nullptr; }
    if (dev_num_slots_per_) { cudaFree(dev_num_slots_per_); dev_num_slots_per_ = nullptr; }
    radix_total_slots_ = 0;
    host_build_offsets_.clear();
    host_slot_offsets_.clear();
    host_num_slots_per_.clear();
}

// ===================== Probe 阶段 =====================

Batch GpuHashJoinV2::next() {
    if (!build_done_) {
        build_phase();
    }

    // 输出缓冲列
    std::vector<std::unique_ptr<Column>> output_cols;
    for (const auto& col_def : output_schema_.columns()) {
        output_cols.push_back(make_column(col_def.type));
    }
    size_t output_row_count = 0;

    bool is_left_join = (join_type_ == "left");

    while (true) {
        if (output_row_count >= kOutputBatchSize) {
            return flush_output(std::move(output_cols), output_row_count);
        }

        if (left_exhausted_) {
            if (output_row_count > 0) {
                return flush_output(std::move(output_cols), output_row_count);
            }
            return Batch();
        }

        Batch left_batch = left_->next();
        if (left_batch.empty()) {
            left_exhausted_ = true;
            continue;
        }

        std::vector<int64_t> probe_keys = extract_int64_keys(left_batch, left_key_);
        size_t num_probe = probe_keys.size();
        if (num_probe == 0) continue;

        std::vector<int64_t> host_left_idx;
        std::vector<int64_t> host_right_idx;
        size_t total_count = 0;

        if (use_radix_partition_) {
            // Task 1: Radix Partition 路径（大数据量逐分区 probe）
            probe_radix(probe_keys.data(), num_probe, host_left_idx, host_right_idx);
            total_count = host_left_idx.size();
            if (total_count == 0) continue;
        } else {
            // 原路径：全局 hash table probe（build_size <= 1M）
            GpuBuffer<int64_t> dev_probe_keys(num_probe);
            dev_probe_keys.copy_from_host(probe_keys.data(), num_probe);

            size_t* dev_count = nullptr;
            cudaMalloc(&dev_count, sizeof(size_t));
            LIGHTNINGDB_CHECK_CUDA_ERROR();
            cudaMemsetAsync(dev_count, 0, sizeof(size_t));
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            int block_size = 256;
            size_t grid = (num_probe + block_size - 1) / block_size;

            // Pass 1: count
        if (use_shared_memory_) {
            // V2 路径：shared memory probe
            size_t smem_size = num_slots_ * sizeof(HashSlot);

            // opt-in 动态 shared memory（如果 > 48KB）
            if (smem_size > 48 * 1024) {
                if (is_left_join) {
                    cudaFuncSetAttribute(probe_count_kernel_shared_left,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem_size));
                } else {
                    cudaFuncSetAttribute(probe_count_kernel_shared_inner,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem_size));
                }
                LIGHTNINGDB_CHECK_CUDA_ERROR();
            }

            if (is_left_join) {
                probe_count_kernel_shared_left<<<grid, block_size, smem_size>>>(
                    dev_probe_keys.data(), num_probe,
                    static_cast<const HashSlot*>(dev_slots_),
                    static_cast<const int32_t*>(dev_build_next_),
                    num_slots_, dev_count);
            } else {
                probe_count_kernel_shared_inner<<<grid, block_size, smem_size>>>(
                    dev_probe_keys.data(), num_probe,
                    static_cast<const HashSlot*>(dev_slots_),
                    static_cast<const int32_t*>(dev_build_next_),
                    num_slots_, dev_count);
            }
        } else {
            // Fallback: V1 global memory probe
            if (is_left_join) {
                probe_count_kernel_left<<<grid, block_size>>>(
                    dev_probe_keys.data(), num_probe,
                    static_cast<const HashSlot*>(dev_slots_),
                    static_cast<const int32_t*>(dev_build_next_),
                    num_slots_, dev_count);
            } else {
                probe_count_kernel_inner<<<grid, block_size>>>(
                    dev_probe_keys.data(), num_probe,
                    static_cast<const HashSlot*>(dev_slots_),
                    static_cast<const int32_t*>(dev_build_next_),
                    num_slots_, dev_count);
            }
        }
        cudaDeviceSynchronize();
        LIGHTNINGDB_CHECK_CUDA_ERROR();

            total_count = 0;
            cudaMemcpy(&total_count, dev_count, sizeof(size_t), cudaMemcpyDeviceToHost);
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            if (total_count == 0) {
                cudaFree(dev_count);
                continue;
            }

        GpuBuffer<int64_t> dev_out_left(total_count);
        GpuBuffer<int64_t> dev_out_right(total_count);
        cudaMemsetAsync(dev_count, 0, sizeof(size_t));

        // Pass 2: write
        if (use_shared_memory_) {
            size_t smem_size = num_slots_ * sizeof(HashSlot);
            if (smem_size > 48 * 1024) {
                if (is_left_join) {
                    cudaFuncSetAttribute(probe_write_kernel_shared_left,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem_size));
                } else {
                    cudaFuncSetAttribute(probe_write_kernel_shared_inner,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem_size));
                }
                LIGHTNINGDB_CHECK_CUDA_ERROR();
            }

            if (is_left_join) {
                probe_write_kernel_shared_left<<<grid, block_size, smem_size>>>(
                    dev_probe_keys.data(), num_probe,
                    static_cast<const HashSlot*>(dev_slots_),
                    static_cast<const int32_t*>(dev_build_next_),
                    num_slots_,
                    dev_out_left.data(), dev_out_right.data(),
                    dev_count);
            } else {
                probe_write_kernel_shared_inner<<<grid, block_size, smem_size>>>(
                    dev_probe_keys.data(), num_probe,
                    static_cast<const HashSlot*>(dev_slots_),
                    static_cast<const int32_t*>(dev_build_next_),
                    num_slots_,
                    dev_out_left.data(), dev_out_right.data(),
                    dev_count);
            }
        } else {
            // Fallback: V1 write kernel
            if (is_left_join) {
                probe_write_kernel_left<<<grid, block_size>>>(
                    dev_probe_keys.data(), num_probe,
                    static_cast<const HashSlot*>(dev_slots_),
                    static_cast<const int32_t*>(dev_build_next_),
                    num_slots_,
                    dev_out_left.data(), dev_out_right.data(),
                    dev_count);
            } else {
                probe_write_kernel_inner<<<grid, block_size>>>(
                    dev_probe_keys.data(), num_probe,
                    static_cast<const HashSlot*>(dev_slots_),
                    static_cast<const int32_t*>(dev_build_next_),
                    num_slots_,
                    dev_out_left.data(), dev_out_right.data(),
                    dev_count);
            }
        }
        cudaDeviceSynchronize();
        LIGHTNINGDB_CHECK_CUDA_ERROR();

            host_left_idx.resize(total_count);
            host_right_idx.resize(total_count);
            dev_out_left.copy_to_host(host_left_idx.data());
            dev_out_right.copy_to_host(host_right_idx.data());
            cudaFree(dev_count);
        }

        // 组装输出列：把所有匹配的行追加到 output_cols
        // 不在内部循环里 flush，匹配 CPU/V1 版本行为
        for (size_t p = 0; p < total_count; p++) {
            int64_t left_idx = host_left_idx[p];
            int64_t right_idx = host_right_idx[p];

            size_t out_col = 0;
            for (size_t c = 0; c < left_batch.columns.size(); c++) {
                copy_value(*output_cols[out_col], left_batch.columns[c],
                          static_cast<size_t>(left_idx));
                out_col++;
            }
            if (right_idx == kNullRight) {
                for (size_t c = left_batch.columns.size(); c < output_cols.size(); c++) {
                    append_null(*output_cols[out_col]);
                    out_col++;
                }
            } else {
                size_t batch_idx, local_row;
                map_right_idx(right_idx, batch_idx, local_row);
                const Batch& rb = right_batches_[batch_idx];
                for (size_t c = 0; c < rb.columns.size(); c++) {
                    copy_value(*output_cols[out_col], rb.columns[c], local_row);
                    out_col++;
                }
            }
            output_row_count++;
        }
        // 本 left batch 处理完毕，回到外层 while 顶部
        // 若 output_row_count >= kOutputBatchSize，下一次迭代会 flush
    }
}

Batch GpuHashJoinV2::flush_output(std::vector<std::unique_ptr<Column>> output_cols,
                                  size_t output_row_count) {
    Batch out;
    out.num_rows = output_row_count;
    out.schema = output_schema_;
    out.columns.reserve(output_cols.size());
    for (auto& col : output_cols) {
        out.columns.push_back(col.get());
    }
    out.owned = std::move(output_cols);
    return out;
}

void GpuHashJoinV2::reset() {
    left_->reset();
    right_->reset();
    right_batches_.clear();
    build_keys_.clear();
    right_row_offsets_.clear();
    free_gpu_resources();
    build_done_ = false;
    left_exhausted_ = false;
    use_shared_memory_ = false;
    use_radix_partition_ = false;  // Task 1: 重置 radix 路径标志
}

}  // namespace lightningdb
