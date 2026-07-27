#include "executor/agg/gpu_agg_operator.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "executor/expr/expr.h"
#include "gpu/memory/gpu_buffer.cuh"
#include "storage/column/column.h"

namespace lightningdb {

namespace {

// 空槽位标记（用 INT64_MIN，因为 INT64_MIN 极少作为合法 group key）
constexpr int64_t kEmptyKey = INT64_MIN;

// int64_t 原子操作辅助：CUDA 内置 atomicCAS 不直接支持 int64_t，
// 需要通过 unsigned long long* 中转。
__device__ __forceinline__ int64_t atomicCAS_i64(int64_t* addr,
                                                   int64_t compare,
                                                   int64_t val) {
    unsigned long long* ull_addr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long ull_compare = static_cast<unsigned long long>(compare);
    unsigned long long ull_val = static_cast<unsigned long long>(val);
    unsigned long long old = atomicCAS(ull_addr, ull_compare, ull_val);
    return static_cast<int64_t>(old);
}

// int64_t 原子加法辅助
__device__ __forceinline__ int64_t atomicAdd_i64(int64_t* addr, int64_t val) {
    unsigned long long* ull_addr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long ull_val = static_cast<unsigned long long>(val);
    unsigned long long old = atomicAdd(ull_addr, ull_val);
    return static_cast<int64_t>(old);
}

// 哈希函数（Murmur3 finalizer，对 int64 充分打散）
__device__ __forceinline__ unsigned int hash_i64(int64_t k) {
    unsigned long long x = static_cast<unsigned long long>(k);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<unsigned int>(x);
}

// ===================== 阶段 0：初始化全局 hash table =====================
__global__ void init_global_ht_kernel(
    int64_t* __restrict__ keys,
    int64_t* __restrict__ count,
    int64_t* __restrict__ sum,
    int64_t* __restrict__ min,
    int64_t* __restrict__ max,
    int ht_capacity,
    int num_aggs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ht_capacity) return;
    keys[idx] = kEmptyKey;
    for (int a = 0; a < num_aggs; a++) {
        count[idx * num_aggs + a] = 0;
        sum[idx * num_aggs + a] = 0;
        min[idx * num_aggs + a] = INT64_MAX;
        max[idx * num_aggs + a] = INT64_MIN;
    }
}

// ===================== 阶段 1：per-block 局部聚合（shared memory）=====================
// shared memory 中维护一个开放寻址 hash table（线性探测）
// 容量 hash_capacity 必须是 2 的幂
//
// shared memory 布局（extern __shared__）：
//   [0 .. hash_capacity)                          -> keys
//   [hash_capacity .. hash_capacity*(1+num_aggs)) -> count
//   [hash_capacity*(1+num_aggs) .. hash_capacity*(1+2*num_aggs)) -> sum
//   [hash_capacity*(1+2*num_aggs) .. hash_capacity*(1+3*num_aggs)) -> min
//   [hash_capacity*(1+3*num_aggs) .. hash_capacity*(1+4*num_aggs)) -> max
__global__ void local_agg_kernel(
    const int64_t* __restrict__ group_keys,
    const int64_t* const* __restrict__ agg_value_cols,  // [num_aggs]，COUNT 可为 nullptr
    size_t num_rows,
    int num_aggs,
    const int* __restrict__ agg_kinds,                   // 0=SUM,1=COUNT,2=AVG,3=MIN,4=MAX
    int hash_capacity,                                   // 2 的幂
    // 输出
    int64_t* __restrict__ local_keys,                    // [num_blocks][hash_capacity]
    int64_t* __restrict__ local_count,                   // [num_blocks][hash_capacity][num_aggs]
    int64_t* __restrict__ local_sum,
    int64_t* __restrict__ local_min,
    int64_t* __restrict__ local_max,
    int* __restrict__ local_group_counts)                // [num_blocks]
{
    extern __shared__ char smem[];
    int64_t* shared_keys = reinterpret_cast<int64_t*>(smem);
    int64_t* shared_count = shared_keys + hash_capacity;
    int64_t* shared_sum = shared_count + hash_capacity * num_aggs;
    int64_t* shared_min = shared_sum + hash_capacity * num_aggs;
    int64_t* shared_max = shared_min + hash_capacity * num_aggs;

    __shared__ int shared_out_count;

    // 初始化所有 slot 为空 + state 为 neutral
    int total_state = hash_capacity * num_aggs;
    for (int i = threadIdx.x; i < hash_capacity; i += blockDim.x) {
        shared_keys[i] = kEmptyKey;
    }
    for (int i = threadIdx.x; i < total_state; i += blockDim.x) {
        shared_count[i] = 0;
        shared_sum[i] = 0;
        shared_min[i] = INT64_MAX;
        shared_max[i] = INT64_MIN;
    }
    if (threadIdx.x == 0) shared_out_count = 0;
    __syncthreads();

    // 处理本线程的数据行
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < num_rows) {
        int64_t key = group_keys[i];

        // 在 shared memory hash table 中找/插入 key（开放寻址 + 线性探测）
        unsigned int h = hash_i64(key) & (hash_capacity - 1);
        int slot = -1;
        for (int probe = 0; probe < hash_capacity; probe++) {
            int64_t existing = atomicCAS_i64(&shared_keys[h], kEmptyKey, key);
            if (existing == kEmptyKey || existing == key) {
                slot = static_cast<int>(h);
                break;
            }
            h = (h + 1) & (hash_capacity - 1);
        }

        // 更新 state（state 已预初始化，无需担心初始化竞态）
        if (slot >= 0) {
            for (int a = 0; a < num_aggs; a++) {
                int kind = agg_kinds[a];
                int64_t val = 1;  // COUNT(*) 默认值
                if (kind != 1 && agg_value_cols[a] != nullptr) {
                    val = agg_value_cols[a][i];
                }

                int idx = slot * num_aggs + a;
                if (kind == 1) {  // COUNT
                    atomicAdd_i64(&shared_count[idx], 1);
                } else if (kind == 0) {  // SUM
                    atomicAdd_i64(&shared_sum[idx], val);
                } else if (kind == 2) {  // AVG
                    atomicAdd_i64(&shared_count[idx], 1);
                    atomicAdd_i64(&shared_sum[idx], val);
                } else if (kind == 3) {  // MIN
                    atomicMin(&shared_min[idx], val);
                } else if (kind == 4) {  // MAX
                    atomicMax(&shared_max[idx], val);
                }
            }
        }
    }

    __syncthreads();

    // 把非空 slot 紧凑地写回 global memory
    size_t block_base = static_cast<size_t>(blockIdx.x) * hash_capacity;
    size_t block_state_base = block_base * num_aggs;

    for (int s = threadIdx.x; s < hash_capacity; s += blockDim.x) {
        if (shared_keys[s] != kEmptyKey) {
            int out_idx = atomicAdd(&shared_out_count, 1);
            local_keys[block_base + out_idx] = shared_keys[s];
            for (int a = 0; a < num_aggs; a++) {
                local_count[block_state_base + out_idx * num_aggs + a] =
                    shared_count[s * num_aggs + a];
                local_sum[block_state_base + out_idx * num_aggs + a] =
                    shared_sum[s * num_aggs + a];
                local_min[block_state_base + out_idx * num_aggs + a] =
                    shared_min[s * num_aggs + a];
                local_max[block_state_base + out_idx * num_aggs + a] =
                    shared_max[s * num_aggs + a];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        local_group_counts[blockIdx.x] = shared_out_count;
    }
}

// ===================== 阶段 2：全局合并（global memory hash table）=====================
__global__ void merge_agg_kernel(
    const int64_t* __restrict__ local_keys,
    const int64_t* __restrict__ local_count,
    const int64_t* __restrict__ local_sum,
    const int64_t* __restrict__ local_min,
    const int64_t* __restrict__ local_max,
    const int* __restrict__ local_group_counts,
    int num_blocks,
    int num_aggs,
    const int* __restrict__ agg_kinds,
    int local_hash_capacity,
    // 全局 hash table（已初始化）
    int64_t* __restrict__ global_keys,
    int64_t* __restrict__ global_count,
    int64_t* __restrict__ global_sum,
    int64_t* __restrict__ global_min,
    int64_t* __restrict__ global_max,
    int ht_capacity)
{
    // 每个 thread 处理一个 (block, local_slot) 局部结果
    int total_local = num_blocks * local_hash_capacity;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_local) return;

    int block_id = idx / local_hash_capacity;
    int slot = idx % local_hash_capacity;

    if (slot >= local_group_counts[block_id]) return;  // 无效 slot

    size_t local_base = static_cast<size_t>(block_id) * local_hash_capacity;
    size_t local_state_base = local_base * num_aggs;
    int64_t key = local_keys[local_base + slot];

    // 在 global hash table 中找/插入 key
    unsigned int h = hash_i64(key) & (ht_capacity - 1);
    int g_slot = -1;
    for (int probe = 0; probe < ht_capacity; probe++) {
        int64_t existing = atomicCAS_i64(&global_keys[h], kEmptyKey, key);
        if (existing == kEmptyKey || existing == key) {
            g_slot = static_cast<int>(h);
            break;
        }
        h = (h + 1) & (ht_capacity - 1);
    }
    if (g_slot < 0) return;  // hash table 满（不应发生）

    // 合并 local state 到 global state
    for (int a = 0; a < num_aggs; a++) {
        int kind = agg_kinds[a];
        int64_t l_count = local_count[local_state_base + slot * num_aggs + a];
        int64_t l_sum = local_sum[local_state_base + slot * num_aggs + a];
        int64_t l_min = local_min[local_state_base + slot * num_aggs + a];
        int64_t l_max = local_max[local_state_base + slot * num_aggs + a];

        size_t g_idx = static_cast<size_t>(g_slot) * num_aggs + a;

        if (kind == 1) {  // COUNT
            atomicAdd_i64(&global_count[g_idx], l_count);
        } else if (kind == 0) {  // SUM
            atomicAdd_i64(&global_sum[g_idx], l_sum);
        } else if (kind == 2) {  // AVG
            atomicAdd_i64(&global_count[g_idx], l_count);
            atomicAdd_i64(&global_sum[g_idx], l_sum);
        } else if (kind == 3) {  // MIN
            atomicMin(&global_min[g_idx], l_min);
        } else if (kind == 4) {  // MAX
            atomicMax(&global_max[g_idx], l_max);
        }
    }
}

// ===================== 阶段 3：紧凑化（提取非空 slot）=====================
__global__ void compact_agg_kernel(
    const int64_t* __restrict__ global_keys,
    const int64_t* __restrict__ global_count,
    const int64_t* __restrict__ global_sum,
    const int64_t* __restrict__ global_min,
    const int64_t* __restrict__ global_max,
    int ht_capacity,
    int num_aggs,
    // 输出
    int64_t* __restrict__ out_keys,
    int64_t* __restrict__ out_count,
    int64_t* __restrict__ out_sum,
    int64_t* __restrict__ out_min,
    int64_t* __restrict__ out_max,
    int* __restrict__ num_groups_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ht_capacity) return;

    if (global_keys[idx] != kEmptyKey) {
        int out_idx = atomicAdd(num_groups_out, 1);
        out_keys[out_idx] = global_keys[idx];
        for (int a = 0; a < num_aggs; a++) {
            out_count[out_idx * num_aggs + a] = global_count[idx * num_aggs + a];
            out_sum[out_idx * num_aggs + a] = global_sum[idx * num_aggs + a];
            out_min[out_idx * num_aggs + a] = global_min[idx * num_aggs + a];
            out_max[out_idx * num_aggs + a] = global_max[idx * num_aggs + a];
        }
    }
}

// 从列读取 int64（按列类型转换，STRING 抛错）
int64_t column_as_int64(const Column* col, size_t row) {
    switch (col->type()) {
        case TypeId::INT32:  return static_cast<const Int32Column*>(col)->get(row);
        case TypeId::INT64:  return static_cast<const Int64Column*>(col)->get(row);
        case TypeId::FLOAT:  return static_cast<int64_t>(static_cast<const FloatColumn*>(col)->get(row));
        case TypeId::DOUBLE: return static_cast<int64_t>(static_cast<const DoubleColumn*>(col)->get(row));
        case TypeId::STRING:
            throw std::runtime_error("GpuAggOperator: STRING column not supported as int64");
    }
    throw std::runtime_error("column_as_int64: unknown type");
}

// 计算 >= n 的最小 2 的幂
size_t next_pow2(size_t n) {
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

}  // namespace

// ===================== GpuAggOperator 实现 =====================

GpuAggOperator::GpuAggOperator(std::unique_ptr<Operator> child,
                               std::vector<std::unique_ptr<Expr>> group_by_exprs,
                               std::vector<AggFunc> agg_funcs,
                               std::vector<std::unique_ptr<Expr>> agg_args,
                               Schema output_schema)
    : child_(std::move(child)),
      group_by_exprs_(std::move(group_by_exprs)),
      agg_funcs_(std::move(agg_funcs)),
      agg_args_(std::move(agg_args)),
      output_schema_(std::move(output_schema)) {}

Batch GpuAggOperator::next() {
    if (done_) return Batch();

    const size_t num_aggs = agg_funcs_.size();
    const bool has_group_by = !group_by_exprs_.empty();

    // M8 限制检查
    if (has_group_by && group_by_exprs_.size() > 1) {
        throw std::runtime_error(
            "GpuAggOperator: M8 only supports single-column GROUP BY");
    }
    if (has_group_by && group_by_exprs_[0]->kind != Expr::COLUMN_REF) {
        throw std::runtime_error(
            "GpuAggOperator: M8 GROUP BY only supports column reference");
    }

    // 1. 从 child 拉取所有 batch，提取 group_keys 和每个 agg 的 values
    std::vector<int64_t> host_group_keys;
    std::vector<std::vector<int64_t>> host_agg_values(num_aggs);

    while (true) {
        Batch input = child_->next();
        if (input.empty()) break;

        int group_col_idx = -1;
        if (has_group_by) {
            group_col_idx = find_column_in_schema(input.schema,
                                                   group_by_exprs_[0]->name);
            if (group_col_idx < 0) {
                throw std::runtime_error(
                    "GpuAggOperator: group by column not found: " +
                    group_by_exprs_[0]->name);
            }
        }

        std::vector<int> agg_col_idx(num_aggs, -1);
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] == AggFunc::COUNT) continue;
            const auto& arg = *agg_args_[a];
            if (arg.kind != Expr::COLUMN_REF) {
                throw std::runtime_error(
                    "GpuAggOperator: agg arg must be column reference");
            }
            agg_col_idx[a] = find_column_in_schema(input.schema, arg.name);
            if (agg_col_idx[a] < 0) {
                throw std::runtime_error(
                    "GpuAggOperator: agg column not found: " + arg.name);
            }
        }

        for (size_t i = 0; i < input.num_rows; i++) {
            host_group_keys.push_back(
                has_group_by ? column_as_int64(input.columns[group_col_idx], i) : 0);
            for (size_t a = 0; a < num_aggs; a++) {
                if (agg_funcs_[a] == AggFunc::COUNT) continue;
                host_agg_values[a].push_back(
                    column_as_int64(input.columns[agg_col_idx[a]], i));
            }
        }
    }

    size_t num_rows = host_group_keys.size();

    // 空输入处理
    if (num_rows == 0) {
        done_ = true;
        if (has_group_by) {
            return Batch();  // SELECT ... GROUP BY → 0 行
        }
        // SELECT COUNT(*) FROM empty → 1 行，全 0
        std::vector<std::unique_ptr<Column>> owned;
        std::vector<Column*> col_ptrs;
        for (size_t a = 0; a < num_aggs; a++) {
            bool is_avg = (agg_funcs_[a] == AggFunc::AVG);
            if (is_avg) {
                auto c = std::make_unique<DoubleColumn>();
                c->append(0.0);
                col_ptrs.push_back(c.get());
                owned.push_back(std::move(c));
            } else {
                auto c = std::make_unique<Int64Column>();
                c->append(0);
                col_ptrs.push_back(c.get());
                owned.push_back(std::move(c));
            }
        }
        Batch out;
        out.num_rows = 1;
        out.columns = std::move(col_ptrs);
        out.schema = output_schema_;
        out.owned = std::move(owned);
        return out;
    }

    // 2. 拷到 GPU
    GpuBuffer<int64_t> dev_group_keys(num_rows);
    dev_group_keys.copy_from_host(host_group_keys.data(), num_rows);

    // 每个 agg 的 values 拷到 GPU，构建 device 指针数组
    std::vector<int64_t*> host_agg_value_ptrs(num_aggs, nullptr);
    std::vector<GpuBuffer<int64_t>> dev_agg_value_buffers;
    for (size_t a = 0; a < num_aggs; a++) {
        if (agg_funcs_[a] == AggFunc::COUNT) {
            host_agg_value_ptrs[a] = nullptr;
        } else {
            dev_agg_value_buffers.emplace_back(num_rows);
            dev_agg_value_buffers.back().copy_from_host(
                host_agg_values[a].data(), num_rows);
            host_agg_value_ptrs[a] = dev_agg_value_buffers.back().data();
        }
    }
    // 把指针数组本身拷到 device
    GpuBuffer<int64_t*> dev_agg_value_ptrs(num_aggs);
    dev_agg_value_ptrs.copy_from_host(host_agg_value_ptrs.data(), num_aggs);

    // agg_kinds 拷到 device
    std::vector<int> host_agg_kinds(num_aggs);
    for (size_t a = 0; a < num_aggs; a++) {
        host_agg_kinds[a] = agg_func_kind(agg_funcs_[a]);
    }
    GpuBuffer<int> dev_agg_kinds(num_aggs);
    dev_agg_kinds.copy_from_host(host_agg_kinds.data(), num_aggs);

    // 3. 阶段 1：局部聚合
    const int block_size = 256;
    size_t num_blocks = (num_rows + block_size - 1) / block_size;

    // 计算 local hash capacity：基于 num_aggs 动态调整，确保 shared mem ≤ 46KB
    // smem = hash_capacity * sizeof(int64_t) * (1 + 4 * num_aggs)
    //      = hash_capacity * 8 * (1 + 4 * num_aggs)
    // 46KB / (8 * (1 + 4 * num_aggs)) = hash_capacity
    size_t max_local_capacity = 46080 / (8 * (1 + 4 * num_aggs));
    size_t local_hash_capacity = 256;  // 默认 256
    if (local_hash_capacity > max_local_capacity) {
        // 向下取整到 2 的幂
        local_hash_capacity = max_local_capacity;
        size_t p = 1;
        while (p * 2 <= local_hash_capacity) p <<= 1;
        local_hash_capacity = p;
    }
    if (local_hash_capacity < 32) local_hash_capacity = 32;  // 最小 32

    size_t local_total = num_blocks * local_hash_capacity;
    GpuBuffer<int64_t> dev_local_keys(local_total);
    GpuBuffer<int64_t> dev_local_count(local_total * num_aggs);
    GpuBuffer<int64_t> dev_local_sum(local_total * num_aggs);
    GpuBuffer<int64_t> dev_local_min(local_total * num_aggs);
    GpuBuffer<int64_t> dev_local_max(local_total * num_aggs);
    GpuBuffer<int> dev_local_group_counts(num_blocks);

    size_t smem_size = local_hash_capacity * sizeof(int64_t) * (1 + 4 * num_aggs);

    local_agg_kernel<<<num_blocks, block_size, smem_size>>>(
        dev_group_keys.data(),
        dev_agg_value_ptrs.data(),
        num_rows,
        static_cast<int>(num_aggs),
        dev_agg_kinds.data(),
        static_cast<int>(local_hash_capacity),
        dev_local_keys.data(),
        dev_local_count.data(),
        dev_local_sum.data(),
        dev_local_min.data(),
        dev_local_max.data(),
        dev_local_group_counts.data());
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 4. 阶段 2：全局合并
    // 全局 hash table 大小：基于 num_blocks 估算，2 的幂
    // 上界：num_blocks 个 block 各贡献最多 local_hash_capacity 个 group
    // 实际远小于此（大量重复），取 max(256, next_pow2(2 * num_blocks))
    size_t ht_capacity = next_pow2(2 * num_blocks);
    if (ht_capacity < 256) ht_capacity = 256;
    if (ht_capacity > (1u << 20)) ht_capacity = (1u << 20);  // 上限 1M slots
    // 但也要至少 local_hash_capacity（避免 merge 时溢出）
    if (ht_capacity < local_hash_capacity) ht_capacity = local_hash_capacity;

    GpuBuffer<int64_t> dev_global_keys(ht_capacity);
    GpuBuffer<int64_t> dev_global_count(ht_capacity * num_aggs);
    GpuBuffer<int64_t> dev_global_sum(ht_capacity * num_aggs);
    GpuBuffer<int64_t> dev_global_min(ht_capacity * num_aggs);
    GpuBuffer<int64_t> dev_global_max(ht_capacity * num_aggs);

    // 初始化全局 hash table
    int init_block = 256;
    int init_grid = (static_cast<int>(ht_capacity) + init_block - 1) / init_block;
    init_global_ht_kernel<<<init_grid, init_block>>>(
        dev_global_keys.data(),
        dev_global_count.data(),
        dev_global_sum.data(),
        dev_global_min.data(),
        dev_global_max.data(),
        static_cast<int>(ht_capacity),
        static_cast<int>(num_aggs));
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 启动 merge kernel
    int merge_total = static_cast<int>(num_blocks * local_hash_capacity);
    int merge_grid = (merge_total + block_size - 1) / block_size;
    merge_agg_kernel<<<merge_grid, block_size>>>(
        dev_local_keys.data(),
        dev_local_count.data(),
        dev_local_sum.data(),
        dev_local_min.data(),
        dev_local_max.data(),
        dev_local_group_counts.data(),
        static_cast<int>(num_blocks),
        static_cast<int>(num_aggs),
        dev_agg_kinds.data(),
        static_cast<int>(local_hash_capacity),
        dev_global_keys.data(),
        dev_global_count.data(),
        dev_global_sum.data(),
        dev_global_min.data(),
        dev_global_max.data(),
        static_cast<int>(ht_capacity));
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 5. 阶段 3：紧凑化
    // 先估算最大可能 group 数（上界 = ht_capacity），分配输出缓冲
    GpuBuffer<int64_t> dev_out_keys(ht_capacity);
    GpuBuffer<int64_t> dev_out_count(ht_capacity * num_aggs);
    GpuBuffer<int64_t> dev_out_sum(ht_capacity * num_aggs);
    GpuBuffer<int64_t> dev_out_min(ht_capacity * num_aggs);
    GpuBuffer<int64_t> dev_out_max(ht_capacity * num_aggs);
    GpuBuffer<int> dev_num_groups(1);
    cudaMemset(dev_num_groups.data(), 0, sizeof(int));

    int compact_grid = (static_cast<int>(ht_capacity) + block_size - 1) / block_size;
    compact_agg_kernel<<<compact_grid, block_size>>>(
        dev_global_keys.data(),
        dev_global_count.data(),
        dev_global_sum.data(),
        dev_global_min.data(),
        dev_global_max.data(),
        static_cast<int>(ht_capacity),
        static_cast<int>(num_aggs),
        dev_out_keys.data(),
        dev_out_count.data(),
        dev_out_sum.data(),
        dev_out_min.data(),
        dev_out_max.data(),
        dev_num_groups.data());
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 读回 group 数
    int host_num_groups = 0;
    cudaMemcpy(&host_num_groups, dev_num_groups.data(), sizeof(int),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    if (host_num_groups == 0) {
        done_ = true;
        return Batch();
    }

    // 读回输出数据
    std::vector<int64_t> host_out_keys(host_num_groups);
    std::vector<int64_t> host_out_count(host_num_groups * num_aggs);
    std::vector<int64_t> host_out_sum(host_num_groups * num_aggs);
    std::vector<int64_t> host_out_min(host_num_groups * num_aggs);
    std::vector<int64_t> host_out_max(host_num_groups * num_aggs);

    cudaMemcpy(host_out_keys.data(), dev_out_keys.data(),
               host_num_groups * sizeof(int64_t), cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(host_out_count.data(), dev_out_count.data(),
               host_num_groups * num_aggs * sizeof(int64_t),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(host_out_sum.data(), dev_out_sum.data(),
               host_num_groups * num_aggs * sizeof(int64_t),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(host_out_min.data(), dev_out_min.data(),
               host_num_groups * num_aggs * sizeof(int64_t),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(host_out_max.data(), dev_out_max.data(),
               host_num_groups * num_aggs * sizeof(int64_t),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 6. 构建输出 Batch
    size_t num_groups = static_cast<size_t>(host_num_groups);
    std::vector<std::unique_ptr<Column>> owned;
    std::vector<Column*> col_ptrs;

    // group_by 列（如有）
    if (has_group_by) {
        auto gcol = std::make_unique<Int64Column>();
        gcol->reserve(num_groups);
        for (size_t g = 0; g < num_groups; g++) gcol->append(host_out_keys[g]);
        col_ptrs.push_back(gcol.get());
        owned.push_back(std::move(gcol));
    }

    // 每个 agg 一列
    for (size_t a = 0; a < num_aggs; a++) {
        bool is_avg = (agg_funcs_[a] == AggFunc::AVG);
        if (is_avg) {
            auto c = std::make_unique<DoubleColumn>();
            c->reserve(num_groups);
            for (size_t g = 0; g < num_groups; g++) {
                int64_t cnt = host_out_count[g * num_aggs + a];
                int64_t sm = host_out_sum[g * num_aggs + a];
                c->append(cnt > 0 ? static_cast<double>(sm) / static_cast<double>(cnt) : 0.0);
            }
            col_ptrs.push_back(c.get());
            owned.push_back(std::move(c));
        } else {
            auto c = std::make_unique<Int64Column>();
            c->reserve(num_groups);
            for (size_t g = 0; g < num_groups; g++) {
                int64_t v = 0;
                switch (agg_funcs_[a]) {
                    case AggFunc::SUM:   v = host_out_sum[g * num_aggs + a]; break;
                    case AggFunc::COUNT: v = host_out_count[g * num_aggs + a]; break;
                    case AggFunc::MIN:   v = host_out_min[g * num_aggs + a]; break;
                    case AggFunc::MAX:   v = host_out_max[g * num_aggs + a]; break;
                    case AggFunc::AVG:   break;  // handled above
                }
                c->append(v);
            }
            col_ptrs.push_back(c.get());
            owned.push_back(std::move(c));
        }
    }

    Batch out;
    out.num_rows = num_groups;
    out.columns = std::move(col_ptrs);
    out.schema = output_schema_;
    out.owned = std::move(owned);
    done_ = true;
    return out;
}

void GpuAggOperator::reset() {
    child_->reset();
    done_ = false;
}

}  // namespace lightningdb
