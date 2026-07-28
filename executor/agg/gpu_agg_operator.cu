#include "executor/agg/gpu_agg_operator.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "executor/expr/expr.h"
#include "executor/filter/gpu_filter_operator.h"
#include "executor/filter/predicate.h"
#include "executor/scan/gpu_scan_operator.h"
#include "gpu/kernels/agg_kernels.cuh"
#include "gpu/kernels/reduce_kernels.cuh"
#include "gpu/memory/gpu_buffer.cuh"
#include "gpu/memory/gpu_buffer_pool.cuh"
#include "gpu/memory/pinned_host_buffer.cuh"
#include "gpu/stream/stream_manager.cuh"
#include "storage/chunk/chunk.h"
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

// 注：atomicAdd_i64 已移至 gpu/kernels/agg_kernels.cuh，由 Perfect 与 Baseline 路径共用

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

    // ===== Fused Filter+Agg 路径检测 =====
    // 若 child 是 GpuFilterOperator，把 filter 谓词下推到 agg kernel 内部，
    // 单 kernel 完成"过滤+聚合"，数据只进 GPU 一次。
    GpuFilterOperator* filter_op = dynamic_cast<GpuFilterOperator*>(child_.get());
    bool use_fused = false;
    PredicateInfo pred_info{0, CompareOp::EQ, false, 0, 0.0};
    int filter_col_idx = -1;
    Operator* data_source = child_.get();  // 默认从 child 拉数据

    if (filter_op && has_group_by && group_by_exprs_[0]->kind == Expr::COLUMN_REF) {
        Operator* scan_op = filter_op->child();
        if (scan_op) {
            const Schema& scan_schema = scan_op->output_schema();
            try {
                pred_info = parse_predicate(*filter_op->predicate_expr(), scan_schema);
                // Fused kernel 只支持整型 filter 列（int64 比较）
                TypeId pred_type = scan_schema.column(pred_info.col_idx).type;
                if (pred_type == TypeId::INT32 || pred_type == TypeId::INT64) {
                    use_fused = true;
                    filter_col_idx = pred_info.col_idx;
                    data_source = scan_op;  // 直接从 Scan 拉取，跳过 Filter
                }
            } catch (...) {
                // 谓词解析失败，回退两阶段路径
                use_fused = false;
            }
        }
    }

    // ===== Task 2 (gpu-kernel-warp-optimize): Q1 标量聚合走 CUB 原语 =====
    // 条件：无 GROUP BY 且无 Filter（纯标量聚合，如 SELECT SUM(amount), COUNT(*) FROM orders）
    // 用 cub::DeviceReduce::Sum/Min/Max 替代 perfect_hash_agg_kernel 的 atomicAdd 争用
    if (!has_group_by && filter_op == nullptr) {
        Batch cub_result = next_scalar_cub_chunk_pipelined();
        if (!scalar_cub_fellback_) {
            return cub_result;
        }
        // fellback：继续走 chunk 流水线 / 原装配路径
    }

    // ===== Task 2 (gpu-chunk-pipeline): 尝试 chunk 级流式聚合 =====
    // 当 child 为 GpuScanOperator（或 Filter→Scan）时，逐 chunk 流式处理，
    // 消除装配 host vectors 的串行开销。不适合时回退到原装配路径。
    {
        Batch pipeline_result = next_fused_chunk_pipelined();
        if (!chunk_pipeline_fellback_) {
            // chunk 流水线成功完成（或返回空结果表示 0 group）
            return pipeline_result;
        }
        // fellback：scan 已 reset，继续走原装配路径
    }

    // 1. 从 data_source 拉取所有 batch，提取 group_keys、agg values
    //    （Fused 路径额外提取 filter_col）
    std::vector<int64_t> host_group_keys;
    std::vector<int64_t> host_filter_col;  // 仅 Fused 路径使用
    std::vector<std::vector<int64_t>> host_agg_values(num_aggs);
    int64_t cpu_min_key = INT64_MAX, cpu_max_key = INT64_MIN;

    // 检测 filter_col 是否与某个 agg_value_col 相同（如 Q3 的 amount），
    // 若相同则跳过 filter_col 的重复拷贝，GPU 端直接复用 agg_value 的 buffer。
    int filter_shares_agg = -1;

    size_t batch_count = 0;
    while (true) {
        Batch input = data_source->next();
        if (input.empty()) break;
        batch_count++;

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

        // 首个 batch：检测 filter_col 是否与某个 agg_value_col 指向同一列
        if (batch_count == 1 && use_fused) {
            for (size_t a = 0; a < num_aggs; a++) {
                if (agg_col_idx[a] == filter_col_idx) {
                    filter_shares_agg = static_cast<int>(a);
                    break;
                }
            }
        }

        // ===== 批量拷贝列数据（用 insert 避免 resize 的零填充开销）=====
        const size_t batch_rows = input.num_rows;

        // 拷贝 group_keys 并计算 min/max
        if (has_group_by) {
            const Column* col = input.columns[group_col_idx];
            if (col->type() == TypeId::INT64) {
                const int64_t* src = static_cast<const Int64Column*>(col)->data();
                host_group_keys.insert(host_group_keys.end(), src, src + batch_rows);
                for (size_t i = 0; i < batch_rows; i++) {
                    cpu_min_key = std::min(cpu_min_key, src[i]);
                    cpu_max_key = std::max(cpu_max_key, src[i]);
                }
            } else if (col->type() == TypeId::INT32) {
                const int32_t* src = static_cast<const Int32Column*>(col)->data();
                size_t old_sz = host_group_keys.size();
                host_group_keys.resize(old_sz + batch_rows);
                int64_t* dest = host_group_keys.data() + old_sz;
                for (size_t i = 0; i < batch_rows; i++) {
                    int64_t v = src[i];
                    dest[i] = v;
                    cpu_min_key = std::min(cpu_min_key, v);
                    cpu_max_key = std::max(cpu_max_key, v);
                }
            } else {
                size_t old_sz = host_group_keys.size();
                host_group_keys.resize(old_sz + batch_rows);
                int64_t* dest = host_group_keys.data() + old_sz;
                for (size_t i = 0; i < batch_rows; i++) {
                    int64_t v = column_as_int64(col, i);
                    dest[i] = v;
                    cpu_min_key = std::min(cpu_min_key, v);
                    cpu_max_key = std::max(cpu_max_key, v);
                }
            }
        }

        // 拷贝 filter_col（Fused 路径，但跳过与 agg_value 共享的列）
        if (use_fused && filter_shares_agg < 0) {
            const Column* col = input.columns[filter_col_idx];
            if (col->type() == TypeId::INT64) {
                const int64_t* src = static_cast<const Int64Column*>(col)->data();
                host_filter_col.insert(host_filter_col.end(), src, src + batch_rows);
            } else if (col->type() == TypeId::INT32) {
                const int32_t* src = static_cast<const Int32Column*>(col)->data();
                size_t old_sz = host_filter_col.size();
                host_filter_col.resize(old_sz + batch_rows);
                int64_t* dest = host_filter_col.data() + old_sz;
                for (size_t i = 0; i < batch_rows; i++) dest[i] = src[i];
            } else {
                size_t old_sz = host_filter_col.size();
                host_filter_col.resize(old_sz + batch_rows);
                int64_t* dest = host_filter_col.data() + old_sz;
                for (size_t i = 0; i < batch_rows; i++)
                    dest[i] = column_as_int64(col, i);
            }
        }

        // 拷贝 agg_values
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] == AggFunc::COUNT) continue;
            const Column* col = input.columns[agg_col_idx[a]];
            if (col->type() == TypeId::INT64) {
                const int64_t* src = static_cast<const Int64Column*>(col)->data();
                host_agg_values[a].insert(host_agg_values[a].end(), src, src + batch_rows);
            } else if (col->type() == TypeId::INT32) {
                const int32_t* src = static_cast<const Int32Column*>(col)->data();
                size_t old_sz = host_agg_values[a].size();
                host_agg_values[a].resize(old_sz + batch_rows);
                int64_t* dest = host_agg_values[a].data() + old_sz;
                for (size_t i = 0; i < batch_rows; i++) dest[i] = src[i];
            } else {
                size_t old_sz = host_agg_values[a].size();
                host_agg_values[a].resize(old_sz + batch_rows);
                int64_t* dest = host_agg_values[a].data() + old_sz;
                for (size_t i = 0; i < batch_rows; i++)
                    dest[i] = column_as_int64(col, i);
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

    // Fused 路径：filter_col 拷到 GPU（若与某 agg_value 共享则复用其 buffer）
    GpuBuffer<int64_t> dev_filter_col;
    int64_t* dev_filter_col_ptr = nullptr;  // 传给 kernel 的实际指针
    if (use_fused) {
        if (filter_shares_agg >= 0) {
            // filter_col 与 agg_value[filter_shares_agg] 是同一列，直接复用
            dev_filter_col_ptr = host_agg_value_ptrs[filter_shares_agg];
        } else {
            dev_filter_col = GpuBuffer<int64_t>(num_rows);
            dev_filter_col.copy_from_host(host_filter_col.data(), num_rows);
            dev_filter_col_ptr = dev_filter_col.data();
        }
    }

    // ================ 路径选择：Fused-Perfect / Perfect / Baseline ================
    // 三个路径共用的输出变量（在 if/else 之外声明，末尾统一构建 Batch）
    int host_num_groups = 0;
    std::vector<int64_t> host_out_keys;
    std::vector<int64_t> host_out_count;
    std::vector<int64_t> host_out_sum;
    std::vector<int64_t> host_out_min;
    std::vector<int64_t> host_out_max;

    // 使用拉取时已计算的 CPU min/max（无需额外 GPU kernel launch）
    bool use_perfect = false;
    int64_t min_key = 0, max_key = 0;

    if (has_group_by) {
        min_key = cpu_min_key;
        max_key = cpu_max_key;
        // 值域判断：value_range = max - min + 1 ≤ 2^20
        int64_t range_minus_1 = max_key - min_key;
        if (min_key <= max_key && range_minus_1 >= 0 &&
            range_minus_1 < (1LL << 20)) {
            use_perfect = true;
        }
    }

    // Fused 回退：若 Fused 检测到但值域过大（不走 Perfect），
    // 在 CPU 上应用 filter，然后用 Baseline 路径处理过滤后的数据。
    if (use_fused && !use_perfect) {
        int64_t filter_value = pred_info.is_float
                                   ? static_cast<int64_t>(pred_info.float_val)
                                   : pred_info.int_val;

        std::vector<int64_t> filtered_group_keys;
        std::vector<std::vector<int64_t>> filtered_agg_values(num_aggs);

        for (size_t i = 0; i < num_rows; i++) {
            int64_t val = host_filter_col[i];
            bool pass = false;
            switch (pred_info.op) {
                case CompareOp::EQ: pass = (val == filter_value); break;
                case CompareOp::NE: pass = (val != filter_value); break;
                case CompareOp::LT: pass = (val <  filter_value); break;
                case CompareOp::GT: pass = (val >  filter_value); break;
                case CompareOp::LE: pass = (val <= filter_value); break;
                case CompareOp::GE: pass = (val >= filter_value); break;
            }
            if (pass) {
                filtered_group_keys.push_back(host_group_keys[i]);
                for (size_t a = 0; a < num_aggs; a++) {
                    if (agg_funcs_[a] == AggFunc::COUNT) continue;
                    filtered_agg_values[a].push_back(host_agg_values[a][i]);
                }
            }
        }

        host_group_keys = std::move(filtered_group_keys);
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] == AggFunc::COUNT) continue;
            host_agg_values[a] = std::move(filtered_agg_values[a]);
        }
        num_rows = host_group_keys.size();
        host_filter_col.clear();
        dev_filter_col = GpuBuffer<int64_t>();  // 释放 GPU 内存

        if (num_rows == 0) {
            done_ = true;
            return Batch();  // 过滤后无行，GROUP BY → 0 行
        }

        // 重新拷贝过滤后的数据到 GPU，重新探测 min/max
        dev_group_keys.copy_from_host(host_group_keys.data(), num_rows);
        dev_agg_value_buffers.clear();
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
        dev_agg_value_ptrs.copy_from_host(host_agg_value_ptrs.data(), num_aggs);

        // 重新探测 min/max
        cpu_min_key = INT64_MAX;
        cpu_max_key = INT64_MIN;
        for (int64_t k : host_group_keys) {
            cpu_min_key = std::min(cpu_min_key, k);
            cpu_max_key = std::max(cpu_max_key, k);
        }
        min_key = cpu_min_key;
        max_key = cpu_max_key;
        int64_t range_minus_1 = max_key - min_key;
        use_perfect = (min_key <= max_key && range_minus_1 >= 0 &&
                       range_minus_1 < (1LL << 20));

        use_fused = false;  // 已在 CPU 上过滤，不再使用 Fused kernel
    }

    if (use_fused && use_perfect) {
        // ================ Fused-Perfect 路径 ================
        // 单 kernel 完成"过滤 + Perfect Hash 聚合"
        int64_t value_range = max_key - min_key + 1;
        int64_t sub_size = value_range * static_cast<int64_t>(num_aggs);

        // 分配 final state（多 buffer 合并目标 / 单 buffer 直接使用）
        GpuBuffer<int64_t> dev_perf_state(4 * sub_size);
        GpuBuffer<int> dev_perf_present(value_range);

        const int perf_block = 256;

        int64_t filter_value = pred_info.is_float
                                   ? static_cast<int64_t>(pred_info.float_val)
                                   : pred_info.int_val;
        int filter_op_int = static_cast<int>(pred_info.op);

        // ===== Task 3 (gpu-mempool-pipeline): 分批流水线 =====
        // 数据量 > 2.5M 行时分批处理：stream A 计算批 N 时，stream B 拷贝批 N+1。
        // agg_state 全局一份，kernel 用 atomicAdd 累加，多 stream 并行写安全。
        // 双缓冲：2 个数据 buffer slot 交替使用，批 N 的拷贝与批 N-1 的 kernel 并行。
        const size_t kPipelineBatchSize = 2500000;  // 2.5M 行
        if (num_rows > kPipelineBatchSize) {
            // === 流水线路径（双缓冲 + 增量聚合）===
            // Task 4 (多查询并发): 获取当前线程的 stream，确保 init kernel 和
            // copy_from_host 在线程专属 stream 上执行，避免 cudaDeviceSynchronize
            // 阻塞其他并发查询
            auto& stream_mgr = GpuStreamManager::instance();
            cudaStream_t init_stream = stream_mgr.get_stream(0);

            // 1. 初始化全局 agg_state（一次，所有批共享）
            int init_block = 256;
            int init_grid = static_cast<int>((sub_size + init_block - 1) / init_block);
            init_perfect_state_kernel<<<init_grid, init_block, 0, init_stream>>>(
                dev_perf_state.data(), dev_perf_present.data(),
                sub_size, value_range);

            // 2. 双缓冲数据 buffer（2 slot，交替使用）
            size_t batch_cap = kPipelineBatchSize;
            // group_keys: 每 slot 一个 buffer
            std::vector<GpuBuffer<int64_t>> dev_gk_buf[2];
            for (int s = 0; s < 2; s++) {
                dev_gk_buf[s].emplace_back(batch_cap);
            }
            // filter_col: 仅当 filter 列不与 agg_value 共享时分配
            std::vector<GpuBuffer<int64_t>> dev_fc_buf;
            if (filter_shares_agg < 0) {
                dev_fc_buf.emplace_back(batch_cap);
                dev_fc_buf.emplace_back(batch_cap);
            }
            // agg_values: [2 slot][num_aggs]，COUNT 对应为空 buffer
            std::vector<GpuBuffer<int64_t>> dev_av_buf[2];
            for (int s = 0; s < 2; s++) {
                for (size_t a = 0; a < num_aggs; a++) {
                    if (agg_funcs_[a] == AggFunc::COUNT) {
                        dev_av_buf[s].emplace_back();  // 空 buffer
                    } else {
                        dev_av_buf[s].emplace_back(batch_cap);
                    }
                }
            }
            // device 指针数组（每 slot 一份，指向该 slot 的 agg_value buffer）
            GpuBuffer<int64_t*> dev_av_ptrs_0(num_aggs);
            GpuBuffer<int64_t*> dev_av_ptrs_1(num_aggs);
            {
                std::vector<int64_t*> host_ptrs(num_aggs, nullptr);
                for (size_t a = 0; a < num_aggs; a++) {
                    if (agg_funcs_[a] != AggFunc::COUNT) {
                        host_ptrs[a] = dev_av_buf[0][a].data();
                    }
                }
                dev_av_ptrs_0.copy_from_host(host_ptrs.data(), num_aggs, init_stream);
                for (size_t a = 0; a < num_aggs; a++) {
                    if (agg_funcs_[a] != AggFunc::COUNT) {
                        host_ptrs[a] = dev_av_buf[1][a].data();
                    }
                }
                dev_av_ptrs_1.copy_from_host(host_ptrs.data(), num_aggs, init_stream);
            }
            // 确保全局 state 初始化和指针数组拷贝完成后再启动流水线
            // Task 4: 用 stream 级同步替代 device 级同步，不阻塞其他并发查询
            cudaStreamSynchronize(init_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 3. 流水线循环：交替在 2 个 stream 上拷贝 + launch kernel
            // 时序：stream 0: [拷贝批0][kernel批0]          [拷贝批2][kernel批2]
            //       stream 1:           [拷贝批1][kernel批1]          ...
            // 同 stream 内拷贝和 kernel 顺序执行（stream 语义保证），不需 event。
            // 不同 stream 的 kernel 并行写全局 agg_state，atomicAdd 保证安全。
            size_t num_batches = (num_rows + kPipelineBatchSize - 1) / kPipelineBatchSize;
            for (size_t b = 0; b < num_batches; b++) {
                size_t slot = b % 2;
                cudaStream_t stream = stream_mgr.get_stream(slot);

                size_t batch_start = b * kPipelineBatchSize;
                size_t batch_rows = std::min(kPipelineBatchSize, num_rows - batch_start);

                // 异步拷贝批数据到 buf[slot]（绑定到当前 stream）
                dev_gk_buf[slot][0].copy_from_host(
                    host_group_keys.data() + batch_start, batch_rows, stream);

                // 确定 filter_col 指针
                int64_t* filter_ptr = nullptr;
                if (filter_shares_agg >= 0) {
                    // filter 列与某 agg_value 列相同，直接复用 agg_value buffer
                    filter_ptr = dev_av_buf[slot][filter_shares_agg].data();
                } else {
                    dev_fc_buf[slot].copy_from_host(
                        host_filter_col.data() + batch_start, batch_rows, stream);
                    filter_ptr = dev_fc_buf[slot].data();
                }

                // 拷贝 agg_values
                for (size_t a = 0; a < num_aggs; a++) {
                    if (agg_funcs_[a] == AggFunc::COUNT) continue;
                    dev_av_buf[slot][a].copy_from_host(
                        host_agg_values[a].data() + batch_start, batch_rows, stream);
                }

                // 在 stream 上 launch kernel（累加到全局 agg_state）
                // dev_av_ptrs_X 是 GpuBuffer<int64_t*>，.data() 返回 int64_t**
                const int64_t* const* dev_av_ptrs_ptr = (slot == 0)
                    ? dev_av_ptrs_0.data() : dev_av_ptrs_1.data();
                size_t perf_grid = (batch_rows + perf_block - 1) / perf_block;
                fused_filter_agg_kernel<<<perf_grid, perf_block, 0, stream>>>(
                    dev_gk_buf[slot][0].data(),
                    filter_ptr,
                    filter_value,
                    filter_op_int,
                    dev_av_ptrs_ptr,
                    batch_rows,
                    static_cast<int>(num_aggs),
                    dev_agg_kinds.data(),
                    min_key, value_range,
                    dev_perf_state.data(),                    // agg_count 段
                    dev_perf_state.data() + sub_size,         // agg_sum 段
                    dev_perf_state.data() + 2 * sub_size,     // agg_min 段
                    dev_perf_state.data() + 3 * sub_size,     // agg_max 段
                    dev_perf_present.data());
            }
            // 等待所有 stream 完成
            stream_mgr.synchronize_all();
            LIGHTNINGDB_CHECK_CUDA_ERROR();
        } else {
            // === 单批同步路径（原有逻辑）===

            // ===== 多 buffer 路径 =====
            // 使用固定 256 个 buffer（而非 num_blocks 个），通过 blockIdx.x % num_buffers 映射。
            // 这样显存占用固定（~164MB for 10K groups × 2 aggs），且争用降低 256 倍。
            size_t num_blocks = (num_rows + perf_block - 1) / perf_block;
            const int kNumBuffers = 256;  // 固定 buffer 数量，平衡争用减少与 reduce 开销
            int64_t buffers_stride = sub_size;  // 每个 buffer 的元素数 = value_range * num_aggs
            int64_t seg_stride = static_cast<int64_t>(kNumBuffers) * buffers_stride;
            size_t multi_state_bytes = 4 * static_cast<size_t>(seg_stride) * sizeof(int64_t);
            size_t present_multi_bytes = static_cast<size_t>(kNumBuffers) * static_cast<size_t>(value_range) * sizeof(int);
            size_t total_multi_bytes = multi_state_bytes + present_multi_bytes;

            size_t free_mem = 0, total_mem = 0;
            cudaMemGetInfo(&free_mem, &total_mem);
            // 多 buffer 路径条件：数据量足够大（>100K 行，确保争用存在）
            // 且显存足够（total_multi_bytes < free * 70%）
            bool use_multibuf = (num_rows > 100000) &&
                                (num_blocks > 1) &&
                                (total_multi_bytes < free_mem * 7 / 10);

            GpuBuffer<int64_t> dev_multi_state;    // 默认空，多 buffer 时分配
            GpuBuffer<int> dev_present_multi;       // 默认空

        if (use_multibuf) {
            // ===== 多 buffer 路径：固定 256 个 buffer，降低 atomic 争用 =====
            dev_multi_state = GpuBuffer<int64_t>(4 * static_cast<size_t>(seg_stride));
            dev_present_multi = GpuBuffer<int>(static_cast<size_t>(kNumBuffers) * static_cast<size_t>(value_range));

            int init_block = 256;
            int64_t init_total = seg_stride;
            int init_grid = static_cast<int>((init_total + init_block - 1) / init_block);
            init_multi_buffer_state_kernel<<<init_grid, init_block>>>(
                dev_multi_state.data(), dev_present_multi.data(),
                seg_stride, static_cast<int64_t>(kNumBuffers) * value_range);
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 启动多 buffer Fused kernel（grid 仍为 num_blocks，buffer 索引 = blockIdx.x % kNumBuffers）
            size_t perf_grid = num_blocks;
            fused_filter_agg_kernel_multibuf<<<perf_grid, perf_block>>>(
                dev_group_keys.data(),
                dev_filter_col_ptr,
                filter_value,
                filter_op_int,
                dev_agg_value_ptrs.data(),
                num_rows,
                static_cast<int>(num_aggs),
                dev_agg_kinds.data(),
                min_key, value_range,
                kNumBuffers,
                buffers_stride,
                dev_multi_state.data(),
                dev_present_multi.data());
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 初始化 final state（用于 reduce 输出）
            int init_grid2 = static_cast<int>((sub_size + init_block - 1) / init_block);
            init_perfect_state_kernel<<<init_grid2, init_block>>>(
                dev_perf_state.data(), dev_perf_present.data(),
                sub_size, value_range);
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 合并多 buffer 到 final state
            int64_t reduce_total = value_range * static_cast<int64_t>(num_aggs);
            int reduce_grid = static_cast<int>((reduce_total + init_block - 1) / init_block);
            reduce_multi_buffer_kernel<<<reduce_grid, init_block>>>(
                dev_multi_state.data(),
                kNumBuffers,
                value_range,
                static_cast<int>(num_aggs),
                dev_agg_kinds.data(),
                dev_perf_state.data(),
                dev_present_multi.data(),
                dev_perf_present.data());
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();
        } else {
            // ===== 单 buffer 路径（OOM 回退 / Task 1+2 原路径）=====
            int init_block = 256;
            int init_grid = static_cast<int>((sub_size + init_block - 1) / init_block);
            init_perfect_state_kernel<<<init_grid, init_block>>>(
                dev_perf_state.data(), dev_perf_present.data(),
                sub_size, value_range);
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            size_t perf_grid = (num_rows + perf_block - 1) / perf_block;
            fused_filter_agg_kernel<<<perf_grid, perf_block>>>(
                dev_group_keys.data(),
                dev_filter_col_ptr,
                filter_value,
                filter_op_int,
                dev_agg_value_ptrs.data(),
                num_rows,
                static_cast<int>(num_aggs),
                dev_agg_kinds.data(),
                min_key, value_range,
                dev_perf_state.data(),                    // agg_count 段
                dev_perf_state.data() + sub_size,         // agg_sum 段
                dev_perf_state.data() + 2 * sub_size,     // agg_min 段
                dev_perf_state.data() + 3 * sub_size,     // agg_max 段
                dev_perf_present.data());
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();
        }
        }  // end 单批同步路径

        // 紧凑化（复用 compact_perfect_kernel，多/单 buffer 共用）
        // Task 4: 用线程专属 stream 避免跨查询阻塞
        cudaStream_t compact_stream = GpuStreamManager::instance().get_stream(0);
        GpuBuffer<int64_t> dev_out_keys(value_range);
        GpuBuffer<int64_t> dev_out_count(value_range * num_aggs);
        GpuBuffer<int64_t> dev_out_sum(value_range * num_aggs);
        GpuBuffer<int64_t> dev_out_min(value_range * num_aggs);
        GpuBuffer<int64_t> dev_out_max(value_range * num_aggs);
        GpuBuffer<int> dev_num_groups(1);
        cudaMemsetAsync(dev_num_groups.data(), 0, sizeof(int), compact_stream);

        int compact_grid = static_cast<int>(
            (value_range + perf_block - 1) / perf_block);
        compact_perfect_kernel<<<compact_grid, perf_block, 0, compact_stream>>>(
            dev_perf_state.data(),
            dev_perf_present.data(),
            value_range,
            static_cast<int>(num_aggs),
            min_key,
            dev_out_keys.data(),
            dev_out_count.data(),
            dev_out_sum.data(),
            dev_out_min.data(),
            dev_out_max.data(),
            dev_num_groups.data());
        // Task 4: stream 级同步，不阻塞其他并发查询
        cudaStreamSynchronize(compact_stream);
        LIGHTNINGDB_CHECK_CUDA_ERROR();

        // 读回 group 数
        cudaMemcpyAsync(&host_num_groups, dev_num_groups.data(), sizeof(int),
                   cudaMemcpyDeviceToHost, compact_stream);
        cudaStreamSynchronize(compact_stream);
        LIGHTNINGDB_CHECK_CUDA_ERROR();

        if (host_num_groups == 0) {
            done_ = true;
            return Batch();
        }

        // 读回输出数据
        host_out_keys.resize(host_num_groups);
        host_out_count.resize(static_cast<size_t>(host_num_groups) * num_aggs);
        host_out_sum.resize(static_cast<size_t>(host_num_groups) * num_aggs);
        host_out_min.resize(static_cast<size_t>(host_num_groups) * num_aggs);
        host_out_max.resize(static_cast<size_t>(host_num_groups) * num_aggs);

        cudaMemcpy(host_out_keys.data(), dev_out_keys.data(),
                   static_cast<size_t>(host_num_groups) * sizeof(int64_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
        cudaMemcpy(host_out_count.data(), dev_out_count.data(),
                   static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
        cudaMemcpy(host_out_sum.data(), dev_out_sum.data(),
                   static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
        cudaMemcpy(host_out_min.data(), dev_out_min.data(),
                   static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
        cudaMemcpy(host_out_max.data(), dev_out_max.data(),
                   static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
    } else if (use_perfect) {
        // ================ Perfect Hash 路径 ================
        int64_t value_range = max_key - min_key + 1;
        int64_t sub_size = value_range * static_cast<int64_t>(num_aggs);

        // 分配 final state（多 buffer 合并目标 / 单 buffer 直接使用）
        GpuBuffer<int64_t> dev_perf_state(4 * sub_size);
        GpuBuffer<int> dev_perf_present(value_range);

        // ===== Task 3: 多 buffer 路径 =====
        // 使用固定 256 个 buffer，通过 blockIdx.x % num_buffers 映射。
        const int perf_block = 256;
        size_t num_blocks = (num_rows + perf_block - 1) / perf_block;
        const int kNumBuffers = 256;
        int64_t buffers_stride = sub_size;
        int64_t seg_stride = static_cast<int64_t>(kNumBuffers) * buffers_stride;
        size_t multi_state_bytes = 4 * static_cast<size_t>(seg_stride) * sizeof(int64_t);
        size_t present_multi_bytes = static_cast<size_t>(kNumBuffers) * static_cast<size_t>(value_range) * sizeof(int);
        size_t total_multi_bytes = multi_state_bytes + present_multi_bytes;

        size_t free_mem = 0, total_mem = 0;
        cudaMemGetInfo(&free_mem, &total_mem);
        bool use_multibuf = (num_rows > 100000) &&
                            (num_blocks > 1) &&
                            (total_multi_bytes < free_mem * 7 / 10);

        GpuBuffer<int64_t> dev_multi_state;
        GpuBuffer<int> dev_present_multi;

        if (use_multibuf) {
            // ===== 多 buffer 路径：固定 256 个 buffer，降低 atomic 争用 =====
            dev_multi_state = GpuBuffer<int64_t>(4 * static_cast<size_t>(seg_stride));
            dev_present_multi = GpuBuffer<int>(static_cast<size_t>(kNumBuffers) * static_cast<size_t>(value_range));

            int init_block = 256;
            int64_t init_total = seg_stride;
            int init_grid = static_cast<int>((init_total + init_block - 1) / init_block);
            init_multi_buffer_state_kernel<<<init_grid, init_block>>>(
                dev_multi_state.data(), dev_present_multi.data(),
                seg_stride, static_cast<int64_t>(kNumBuffers) * value_range);
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 启动多 buffer Perfect kernel
            size_t perf_grid = num_blocks;
            perfect_hash_agg_kernel_multibuf<<<perf_grid, perf_block>>>(
                dev_group_keys.data(),
                dev_agg_value_ptrs.data(),
                num_rows,
                static_cast<int>(num_aggs),
                dev_agg_kinds.data(),
                min_key, value_range,
                kNumBuffers,
                buffers_stride,
                dev_multi_state.data(),
                dev_present_multi.data());
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 初始化 final state（用于 reduce 输出）
            int init_grid2 = static_cast<int>((sub_size + init_block - 1) / init_block);
            init_perfect_state_kernel<<<init_grid2, init_block>>>(
                dev_perf_state.data(), dev_perf_present.data(),
                sub_size, value_range);
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 合并多 buffer 到 final state
            int64_t reduce_total = value_range * static_cast<int64_t>(num_aggs);
            int reduce_grid = static_cast<int>((reduce_total + init_block - 1) / init_block);
            reduce_multi_buffer_kernel<<<reduce_grid, init_block>>>(
                dev_multi_state.data(),
                kNumBuffers,
                value_range,
                static_cast<int>(num_aggs),
                dev_agg_kinds.data(),
                dev_perf_state.data(),
                dev_present_multi.data(),
                dev_perf_present.data());
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();
        } else {
            // ===== 单 buffer 路径（OOM 回退 / Task 1 原路径）=====
            int init_block = 256;
            int init_grid = static_cast<int>((sub_size + init_block - 1) / init_block);
            init_perfect_state_kernel<<<init_grid, init_block>>>(
                dev_perf_state.data(), dev_perf_present.data(),
                sub_size, value_range);
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 启动 Perfect Hash 聚合 kernel（每个 thread 处理一行，无 atomicCAS）
            size_t perf_grid = (num_rows + perf_block - 1) / perf_block;
            perfect_hash_agg_kernel<<<perf_grid, perf_block>>>(
                dev_group_keys.data(),
                dev_agg_value_ptrs.data(),
                num_rows,
                static_cast<int>(num_aggs),
                dev_agg_kinds.data(),
                min_key, value_range,
                dev_perf_state.data(),
                dev_perf_present.data());
            cudaDeviceSynchronize();
            LIGHTNINGDB_CHECK_CUDA_ERROR();
        }

        // 紧凑化：把 present=1 的 slot 输出为结果行（多/单 buffer 共用）
        GpuBuffer<int64_t> dev_out_keys(value_range);
        GpuBuffer<int64_t> dev_out_count(value_range * num_aggs);
        GpuBuffer<int64_t> dev_out_sum(value_range * num_aggs);
        GpuBuffer<int64_t> dev_out_min(value_range * num_aggs);
        GpuBuffer<int64_t> dev_out_max(value_range * num_aggs);
        GpuBuffer<int> dev_num_groups(1);
        cudaMemset(dev_num_groups.data(), 0, sizeof(int));

        int compact_grid = static_cast<int>(
            (value_range + perf_block - 1) / perf_block);
        compact_perfect_kernel<<<compact_grid, perf_block>>>(
            dev_perf_state.data(),
            dev_perf_present.data(),
            value_range,
            static_cast<int>(num_aggs),
            min_key,
            dev_out_keys.data(),
            dev_out_count.data(),
            dev_out_sum.data(),
            dev_out_min.data(),
            dev_out_max.data(),
            dev_num_groups.data());
        cudaDeviceSynchronize();
        LIGHTNINGDB_CHECK_CUDA_ERROR();

        // 读回 group 数
        cudaMemcpy(&host_num_groups, dev_num_groups.data(), sizeof(int),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();

        if (host_num_groups == 0) {
            done_ = true;
            return Batch();
        }

        // 读回输出数据
        host_out_keys.resize(host_num_groups);
        host_out_count.resize(static_cast<size_t>(host_num_groups) * num_aggs);
        host_out_sum.resize(static_cast<size_t>(host_num_groups) * num_aggs);
        host_out_min.resize(static_cast<size_t>(host_num_groups) * num_aggs);
        host_out_max.resize(static_cast<size_t>(host_num_groups) * num_aggs);

        cudaMemcpy(host_out_keys.data(), dev_out_keys.data(),
                   static_cast<size_t>(host_num_groups) * sizeof(int64_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
        cudaMemcpy(host_out_count.data(), dev_out_count.data(),
                   static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
        cudaMemcpy(host_out_sum.data(), dev_out_sum.data(),
                   static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
        cudaMemcpy(host_out_min.data(), dev_out_min.data(),
                   static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
        cudaMemcpy(host_out_max.data(), dev_out_max.data(),
                   static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
    } else {
    // ================ Baseline 路径（开放寻址 hash table，原实现）================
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
    cudaMemcpy(&host_num_groups, dev_num_groups.data(), sizeof(int),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    if (host_num_groups == 0) {
        done_ = true;
        return Batch();
    }

    // 读回输出数据
    host_out_keys.resize(host_num_groups);
    host_out_count.resize(host_num_groups * num_aggs);
    host_out_sum.resize(host_num_groups * num_aggs);
    host_out_min.resize(host_num_groups * num_aggs);
    host_out_max.resize(host_num_groups * num_aggs);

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
    }  // end Baseline else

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

// ===================== Task 2 (gpu-chunk-pipeline): chunk 级流式聚合 =====================
// 核心思想：不装配，直接流式处理。逐 chunk 从 Scan 拉取 → 填充 PinnedHostBuffer →
// 异步拷 GPU → kernel 用 atomicAdd 累加到同一份全局 agg_state。双缓冲让 CPU 拉 chunk
// 与 GPU kernel 并行，消除原路径中"拼 host vectors 再算"的 ~75ms 串行装配开销。
Batch GpuAggOperator::next_fused_chunk_pipelined() {
    chunk_pipeline_fellback_ = false;
    const size_t num_aggs = agg_funcs_.size();
    const bool has_group_by = !group_by_exprs_.empty();

    // 标量聚合（无 GROUP BY）也走 chunk 流水线：
    // value_range=1, min_key=0, group_keys 用 dummy 全 0 buffer，
    // 所有行累加到单 slot agg_state[0]。

    // ===== 1. 检测 child 类型，提取 scan 和谓词 =====
    GpuFilterOperator* filter_op = dynamic_cast<GpuFilterOperator*>(child_.get());
    GpuScanOperator* scan_op = nullptr;
    bool use_fused = false;
    PredicateInfo pred_info{0, CompareOp::EQ, false, 0, 0.0};
    int filter_col_idx = -1;

    if (filter_op) {
        // Filter→Scan：提取谓词，直接从 Scan 拉原始数据
        scan_op = dynamic_cast<GpuScanOperator*>(filter_op->child());
        if (!scan_op) {
            chunk_pipeline_fellback_ = true;
            return Batch();
        }
        try {
            pred_info = parse_predicate(*filter_op->predicate_expr(),
                                        scan_op->output_schema());
            // Fused kernel 只支持整型 filter 列
            TypeId pred_type = scan_op->output_schema().column(pred_info.col_idx).type;
            if (pred_type != TypeId::INT32 && pred_type != TypeId::INT64) {
                chunk_pipeline_fellback_ = true;
                return Batch();
            }
            use_fused = true;
            filter_col_idx = pred_info.col_idx;
        } catch (...) {
            chunk_pipeline_fellback_ = true;
            return Batch();
        }
    } else {
        // 直接 Scan（无 Filter）
        scan_op = dynamic_cast<GpuScanOperator*>(child_.get());
        if (!scan_op) {
            chunk_pipeline_fellback_ = true;
            return Batch();
        }
    }

    // ===== 2. 从 scan_schema 查找列索引 =====
    const Schema& scan_schema = scan_op->output_schema();
    int group_col_idx = -1;
    if (has_group_by) {
        group_col_idx = find_column_in_schema(scan_schema,
                                               group_by_exprs_[0]->name);
        if (group_col_idx < 0) {
            chunk_pipeline_fellback_ = true;
            return Batch();
        }
    }

    std::vector<int> agg_col_idx(num_aggs, -1);
    for (size_t a = 0; a < num_aggs; a++) {
        if (agg_funcs_[a] == AggFunc::COUNT) continue;
        const auto& arg = *agg_args_[a];
        if (arg.kind != Expr::COLUMN_REF) {
            chunk_pipeline_fellback_ = true;
            return Batch();
        }
        agg_col_idx[a] = find_column_in_schema(scan_schema, arg.name);
        if (agg_col_idx[a] < 0) {
            chunk_pipeline_fellback_ = true;
            return Batch();
        }
    }

    // 检测 filter_col 是否与某个 agg_value_col 共享（如 Q3 的 amount）
    int filter_shares_agg = -1;
    if (use_fused) {
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_col_idx[a] == filter_col_idx) {
                filter_shares_agg = static_cast<int>(a);
                break;
            }
        }
    }

    // ===== 3. CPU 扫描所有 chunk，计算 group key 的全局 min/max =====
    // 只读列数据计算 min/max，不做 vector 装配，开销远小于原路径的 insert。
    // 标量聚合（无 GROUP BY）：min_key=0, value_range=1，无需计算 min/max
    scan_op->reset();
    // 标量聚合：gmin=gmax=0 → value_range=1；有 GROUP BY：正常探测 min/max
    int64_t gmin = has_group_by ? INT64_MAX : 0;
    int64_t gmax = has_group_by ? INT64_MIN : 0;
    size_t total_rows = 0;
    int chunk_count = 0;
    while (true) {
        Batch b = scan_op->next();
        if (b.empty()) break;
        chunk_count++;
        total_rows += b.num_rows;
        if (!has_group_by) continue;  // 标量聚合无需 min/max
        const Column* col = b.columns[group_col_idx];
        if (col->type() == TypeId::INT64) {
            const int64_t* data = static_cast<const Int64Column*>(col)->data();
            for (size_t i = 0; i < b.num_rows; i++) {
                if (data[i] < gmin) gmin = data[i];
                if (data[i] > gmax) gmax = data[i];
            }
        } else if (col->type() == TypeId::INT32) {
            const int32_t* data = static_cast<const Int32Column*>(col)->data();
            for (size_t i = 0; i < b.num_rows; i++) {
                int64_t v = data[i];
                if (v < gmin) gmin = v;
                if (v > gmax) gmax = v;
            }
        } else {
            for (size_t i = 0; i < b.num_rows; i++) {
                int64_t v = column_as_int64(col, i);
                if (v < gmin) gmin = v;
                if (v > gmax) gmax = v;
            }
        }
    }
    scan_op->reset();

    // ===== 4. 空输入 / 值域过大 / 单 chunk → 回退原路径 =====
    if (total_rows == 0 || gmin > gmax) {
        chunk_pipeline_fellback_ = true;
        return Batch();
    }
    int64_t range = gmax - gmin + 1;
    if (range > (1LL << 20)) {
        // 值域超过 Perfect Hash 上限，回退原路径
        chunk_pipeline_fellback_ = true;
        return Batch();
    }
    if (chunk_count <= 1) {
        // 单 chunk：走原同步路径（回退）
        chunk_pipeline_fellback_ = true;
        return Batch();
    }

    // ===== Task 3 (gpu-data-residency): 检测列驻留，命中则单 kernel 处理整列 =====
    // 若 scan 启用了驻留且 group_keys/agg_value/filter 列均在 GpuBufferPool 中，
    // 直接对整列 GPU 数组做一次 perfect_hash_agg_kernel / fused_filter_agg_kernel，
    // 无需逐 chunk 拷贝（数据已在 GPU，整列处理更快）。
    // 仅支持 has_group_by（Q2/Q3）；标量聚合（无 GROUP BY）由 Q1 CUB 路径处理。
    if (has_group_by && scan_op->use_residency()) {
        uint32_t table_id = scan_op->table_id();
        bool all_resident = true;

        // 检测 group_keys 列
        int64_t* gpu_group_keys = GpuBufferPool::instance().get_column_gpu_ptr(
            table_id, static_cast<uint32_t>(group_col_idx));
        if (gpu_group_keys == nullptr) all_resident = false;

        // 检测 agg_value 列（COUNT 跳过）
        std::vector<int64_t*> gpu_agg_values(num_aggs, nullptr);
        if (all_resident) {
            for (size_t a = 0; a < num_aggs; a++) {
                if (agg_funcs_[a] == AggFunc::COUNT) continue;
                gpu_agg_values[a] = GpuBufferPool::instance().get_column_gpu_ptr(
                    table_id, static_cast<uint32_t>(agg_col_idx[a]));
                if (gpu_agg_values[a] == nullptr) {
                    all_resident = false;
                    break;
                }
            }
        }

        // 检测 filter 列（Fused 路径）
        int64_t* gpu_filter_col = nullptr;
        if (all_resident && use_fused) {
            if (filter_shares_agg >= 0) {
                // filter 列与某 agg_value 列相同，复用其指针
                gpu_filter_col = gpu_agg_values[filter_shares_agg];
            } else {
                gpu_filter_col = GpuBufferPool::instance().get_column_gpu_ptr(
                    table_id, static_cast<uint32_t>(filter_col_idx));
                if (gpu_filter_col == nullptr) all_resident = false;
            }
        }

        if (all_resident) {
            // ===== 命中驻留：单 kernel 处理整列 =====
            // Task 4 (多查询并发): 所有 kernel launch 和拷贝绑定到线程专属 stream，
            // 用 cudaStreamSynchronize 替代 cudaDeviceSynchronize，避免阻塞其他并发查询
            auto& stream_mgr = GpuStreamManager::instance();
            cudaStream_t res_stream = stream_mgr.get_stream(0);

            int64_t value_range = range;
            int64_t sub_size = value_range * static_cast<int64_t>(num_aggs);

            // 分配并初始化全局 agg_state
            GpuBuffer<int64_t> dev_perf_state(4 * sub_size);
            GpuBuffer<int> dev_perf_present(value_range);

            const int perf_block = 256;
            int init_block = 256;
            int init_grid = static_cast<int>((sub_size + init_block - 1) / init_block);
            init_perfect_state_kernel<<<init_grid, init_block, 0, res_stream>>>(
                dev_perf_state.data(), dev_perf_present.data(),
                sub_size, value_range);
            cudaStreamSynchronize(res_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // agg_kinds 拷到 device（绑定到 res_stream）
            std::vector<int> host_agg_kinds(num_aggs);
            for (size_t a = 0; a < num_aggs; a++) {
                host_agg_kinds[a] = agg_func_kind(agg_funcs_[a]);
            }
            GpuBuffer<int> dev_agg_kinds(num_aggs);
            dev_agg_kinds.copy_from_host(host_agg_kinds.data(), num_aggs, res_stream);

            // 构建 agg_value_cols 的 device 指针数组
            std::vector<int64_t*> host_av_ptrs(num_aggs, nullptr);
            for (size_t a = 0; a < num_aggs; a++) {
                if (agg_funcs_[a] != AggFunc::COUNT) {
                    host_av_ptrs[a] = gpu_agg_values[a];
                }
            }
            GpuBuffer<int64_t*> dev_av_ptrs(num_aggs);
            dev_av_ptrs.copy_from_host(host_av_ptrs.data(), num_aggs, res_stream);

            cudaStreamSynchronize(res_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 单次 kernel launch 处理整列数据（无 H2D，无逐 chunk）
            size_t perf_grid = (total_rows + perf_block - 1) / perf_block;
            int64_t filter_value = use_fused ? (pred_info.is_float
                                                ? static_cast<int64_t>(pred_info.float_val)
                                                : pred_info.int_val)
                                              : 0;
            int filter_op_int = use_fused ? static_cast<int>(pred_info.op) : 0;

            if (use_fused) {
                fused_filter_agg_kernel<<<perf_grid, perf_block, 0, res_stream>>>(
                    gpu_group_keys,
                    gpu_filter_col,
                    filter_value,
                    filter_op_int,
                    dev_av_ptrs.data(),
                    total_rows,
                    static_cast<int>(num_aggs),
                    dev_agg_kinds.data(),
                    gmin, value_range,
                    dev_perf_state.data(),
                    dev_perf_state.data() + sub_size,
                    dev_perf_state.data() + 2 * sub_size,
                    dev_perf_state.data() + 3 * sub_size,
                    dev_perf_present.data());
            } else {
                perfect_hash_agg_kernel<<<perf_grid, perf_block, 0, res_stream>>>(
                    gpu_group_keys,
                    dev_av_ptrs.data(),
                    total_rows,
                    static_cast<int>(num_aggs),
                    dev_agg_kinds.data(),
                    gmin, value_range,
                    dev_perf_state.data(),
                    dev_perf_present.data());
            }
            cudaStreamSynchronize(res_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 紧凑化并输出
            GpuBuffer<int64_t> dev_out_keys(value_range);
            GpuBuffer<int64_t> dev_out_count(value_range * num_aggs);
            GpuBuffer<int64_t> dev_out_sum(value_range * num_aggs);
            GpuBuffer<int64_t> dev_out_min(value_range * num_aggs);
            GpuBuffer<int64_t> dev_out_max(value_range * num_aggs);
            GpuBuffer<int> dev_num_groups(1);
            cudaMemsetAsync(dev_num_groups.data(), 0, sizeof(int), res_stream);

            int compact_grid = static_cast<int>(
                (value_range + perf_block - 1) / perf_block);
            compact_perfect_kernel<<<compact_grid, perf_block, 0, res_stream>>>(
                dev_perf_state.data(),
                dev_perf_present.data(),
                value_range,
                static_cast<int>(num_aggs),
                gmin,
                dev_out_keys.data(),
                dev_out_count.data(),
                dev_out_sum.data(),
                dev_out_min.data(),
                dev_out_max.data(),
                dev_num_groups.data());
            cudaStreamSynchronize(res_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            int host_num_groups = 0;
            cudaMemcpyAsync(&host_num_groups, dev_num_groups.data(), sizeof(int),
                       cudaMemcpyDeviceToHost, res_stream);
            cudaStreamSynchronize(res_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            if (host_num_groups == 0) {
                done_ = true;
                return Batch();
            }

            std::vector<int64_t> host_out_keys(host_num_groups);
            std::vector<int64_t> host_out_count(static_cast<size_t>(host_num_groups) * num_aggs);
            std::vector<int64_t> host_out_sum(static_cast<size_t>(host_num_groups) * num_aggs);
            std::vector<int64_t> host_out_min(static_cast<size_t>(host_num_groups) * num_aggs);
            std::vector<int64_t> host_out_max(static_cast<size_t>(host_num_groups) * num_aggs);

            cudaMemcpyAsync(host_out_keys.data(), dev_out_keys.data(),
                       static_cast<size_t>(host_num_groups) * sizeof(int64_t),
                       cudaMemcpyDeviceToHost, res_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();
            cudaMemcpyAsync(host_out_count.data(), dev_out_count.data(),
                       static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                       cudaMemcpyDeviceToHost, res_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();
            cudaMemcpyAsync(host_out_sum.data(), dev_out_sum.data(),
                       static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                       cudaMemcpyDeviceToHost, res_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();
            cudaMemcpyAsync(host_out_min.data(), dev_out_min.data(),
                       static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                       cudaMemcpyDeviceToHost, res_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();
            cudaMemcpyAsync(host_out_max.data(), dev_out_max.data(),
                       static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
                       cudaMemcpyDeviceToHost, res_stream);
            cudaStreamSynchronize(res_stream);
            LIGHTNINGDB_CHECK_CUDA_ERROR();

            // 构建输出 Batch
            size_t num_groups = static_cast<size_t>(host_num_groups);
            std::vector<std::unique_ptr<Column>> owned;
            std::vector<Column*> col_ptrs;

            auto gcol = std::make_unique<Int64Column>();
            gcol->reserve(num_groups);
            for (size_t g = 0; g < num_groups; g++) gcol->append(host_out_keys[g]);
            col_ptrs.push_back(gcol.get());
            owned.push_back(std::move(gcol));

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
                            case AggFunc::AVG:   break;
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
        // 未全部命中：回退原逐 chunk 流水线路径
    }

    // ===== 5. 分配并初始化全局 agg_state =====
    // Task 4 (多查询并发): 获取线程专属 stream，init kernel 和 copy_from_host
    // 在线程 stream 上执行，用 stream 级同步替代 cudaDeviceSynchronize，
    // 避免阻塞其他并发查询
    auto& stream_mgr = GpuStreamManager::instance();
    cudaStream_t init_stream = stream_mgr.get_stream(0);

    int64_t value_range = range;
    int64_t sub_size = value_range * static_cast<int64_t>(num_aggs);

    GpuBuffer<int64_t> dev_perf_state(4 * sub_size);
    GpuBuffer<int> dev_perf_present(value_range);

    const int perf_block = 256;
    int init_block = 256;
    int init_grid = static_cast<int>((sub_size + init_block - 1) / init_block);
    init_perfect_state_kernel<<<init_grid, init_block, 0, init_stream>>>(
        dev_perf_state.data(), dev_perf_present.data(),
        sub_size, value_range);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // agg_kinds 拷到 device（绑定到 init_stream）
    std::vector<int> host_agg_kinds(num_aggs);
    for (size_t a = 0; a < num_aggs; a++) {
        host_agg_kinds[a] = agg_func_kind(agg_funcs_[a]);
    }
    GpuBuffer<int> dev_agg_kinds(num_aggs);
    dev_agg_kinds.copy_from_host(host_agg_kinds.data(), num_aggs, init_stream);

    // ===== 6. 准备双缓冲（2 GPU slot + 2 PinnedHostBuffer slot）=====
    // buffer 大小按 Chunk::kMaxRows（65536）分配，所有 chunk 均可容纳
    size_t max_chunk_rows = Chunk::kMaxRows;

    // GPU buffer slots：group_keys
    std::vector<GpuBuffer<int64_t>> dev_gk[2];
    for (int s = 0; s < 2; s++) {
        dev_gk[s].emplace_back(max_chunk_rows);
    }
    // GPU buffer slots：filter_col（仅 Fused 且 filter 列不与 agg_value 共享时）
    std::vector<GpuBuffer<int64_t>> dev_fc;
    if (use_fused && filter_shares_agg < 0) {
        dev_fc.emplace_back(max_chunk_rows);
        dev_fc.emplace_back(max_chunk_rows);
    }
    // GPU buffer slots：agg_values [2 slot][num_aggs]，COUNT 为空 buffer
    std::vector<GpuBuffer<int64_t>> dev_av[2];
    for (int s = 0; s < 2; s++) {
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] == AggFunc::COUNT) {
                dev_av[s].emplace_back();  // 空 buffer
            } else {
                dev_av[s].emplace_back(max_chunk_rows);
            }
        }
    }
    // device 指针数组（每 slot 一份，指向该 slot 的 agg_value buffer）
    GpuBuffer<int64_t*> dev_av_ptrs_0(num_aggs);
    GpuBuffer<int64_t*> dev_av_ptrs_1(num_aggs);
    {
        std::vector<int64_t*> host_ptrs(num_aggs, nullptr);
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] != AggFunc::COUNT) {
                host_ptrs[a] = dev_av[0][a].data();
            }
        }
        dev_av_ptrs_0.copy_from_host(host_ptrs.data(), num_aggs, init_stream);
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] != AggFunc::COUNT) {
                host_ptrs[a] = dev_av[1][a].data();
            }
        }
        dev_av_ptrs_1.copy_from_host(host_ptrs.data(), num_aggs, init_stream);
    }

    // PinnedHostBuffer slots：group_keys
    std::vector<PinnedHostBuffer<int64_t>> host_gk[2];
    for (int s = 0; s < 2; s++) {
        host_gk[s].emplace_back(max_chunk_rows);
    }
    // PinnedHostBuffer slots：filter_col
    std::vector<PinnedHostBuffer<int64_t>> host_fc;
    if (use_fused && filter_shares_agg < 0) {
        host_fc.emplace_back(max_chunk_rows);
        host_fc.emplace_back(max_chunk_rows);
    }
    // PinnedHostBuffer slots：agg_values [2 slot][num_aggs]
    std::vector<PinnedHostBuffer<int64_t>> host_av[2];
    for (int s = 0; s < 2; s++) {
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] == AggFunc::COUNT) {
                host_av[s].emplace_back();  // 空 buffer
            } else {
                host_av[s].emplace_back(max_chunk_rows);
            }
        }
    }

    // 确保 state 初始化和指针数组拷贝完成后再启动流水线
    // Task 4: 用 stream 级同步替代 device 级同步，不阻塞其他并发查询
    cudaStreamSynchronize(init_stream);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // ===== 7. 流水线循环 =====
    // stream_mgr 已在步骤 5 获取

    int64_t filter_value = use_fused ? (pred_info.is_float
                                           ? static_cast<int64_t>(pred_info.float_val)
                                           : pred_info.int_val)
                                     : 0;
    int filter_op_int = use_fused ? static_cast<int>(pred_info.op) : 0;

    // 辅助 lambda：从 chunk 的 Column 提取数据到 PinnedHostBuffer
    auto fill_host_buf = [&](Batch& b, int slot) {
        size_t rows = b.num_rows;
        // group_keys（标量聚合时填 0，kernel 中 slot = 0 - min_key(0) = 0）
        int64_t* gk_dest = host_gk[slot][0].data();
        if (has_group_by) {
            const Column* gk_col = b.columns[group_col_idx];
            if (gk_col->type() == TypeId::INT64) {
                const int64_t* src = static_cast<const Int64Column*>(gk_col)->data();
                std::memcpy(gk_dest, src, rows * sizeof(int64_t));
            } else if (gk_col->type() == TypeId::INT32) {
                const int32_t* src = static_cast<const Int32Column*>(gk_col)->data();
                for (size_t i = 0; i < rows; i++) gk_dest[i] = src[i];
            } else {
                for (size_t i = 0; i < rows; i++) gk_dest[i] = column_as_int64(gk_col, i);
            }
        } else {
            // 标量聚合：group_keys 全 0，所有行落 slot 0
            std::memset(gk_dest, 0, rows * sizeof(int64_t));
        }
        // filter_col（仅 Fused 且不共享时）
        if (use_fused && filter_shares_agg < 0) {
            const Column* fc_col = b.columns[filter_col_idx];
            int64_t* fc_dest = host_fc[slot].data();
            if (fc_col->type() == TypeId::INT64) {
                const int64_t* src = static_cast<const Int64Column*>(fc_col)->data();
                std::memcpy(fc_dest, src, rows * sizeof(int64_t));
            } else if (fc_col->type() == TypeId::INT32) {
                const int32_t* src = static_cast<const Int32Column*>(fc_col)->data();
                for (size_t i = 0; i < rows; i++) fc_dest[i] = src[i];
            } else {
                for (size_t i = 0; i < rows; i++) fc_dest[i] = column_as_int64(fc_col, i);
            }
        }
        // agg_values
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] == AggFunc::COUNT) continue;
            const Column* av_col = b.columns[agg_col_idx[a]];
            int64_t* av_dest = host_av[slot][a].data();
            if (av_col->type() == TypeId::INT64) {
                const int64_t* src = static_cast<const Int64Column*>(av_col)->data();
                std::memcpy(av_dest, src, rows * sizeof(int64_t));
            } else if (av_col->type() == TypeId::INT32) {
                const int32_t* src = static_cast<const Int32Column*>(av_col)->data();
                for (size_t i = 0; i < rows; i++) av_dest[i] = src[i];
            } else {
                for (size_t i = 0; i < rows; i++) av_dest[i] = column_as_int64(av_col, i);
            }
        }
    };

    // 辅助 lambda：从 PinnedHostBuffer 异步拷贝到 GPU buffer
    auto copy_to_gpu = [&](int slot, cudaStream_t stream, size_t rows) {
        dev_gk[slot][0].copy_from_host(host_gk[slot][0].data(), rows, stream);
        if (use_fused && filter_shares_agg < 0) {
            dev_fc[slot].copy_from_host(host_fc[slot].data(), rows, stream);
        }
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] == AggFunc::COUNT) continue;
            dev_av[slot][a].copy_from_host(host_av[slot][a].data(), rows, stream);
        }
    };

    // 预拉 chunk 0：填充 host_buf[0]，异步拷到 gpu_buf[0]（stream 0）
    Batch first_batch = scan_op->next();
    fill_host_buf(first_batch, 0);
    size_t slot_rows[2] = {first_batch.num_rows, 0};
    cudaStream_t stream0 = stream_mgr.get_stream(0);
    copy_to_gpu(0, stream0, first_batch.num_rows);

    // 流水线主循环
    for (int i = 0; i < chunk_count; i++) {
        int slot = i % 2;
        cudaStream_t stream = stream_mgr.get_stream(slot);

        // 如果不是最后一个 chunk：CPU 并行拉下一 chunk + 异步拷到另一 slot
        if (i < chunk_count - 1) {
            Batch next_batch = scan_op->next();
            int next_slot = (i + 1) % 2;
            fill_host_buf(next_batch, next_slot);
            cudaStream_t next_stream = stream_mgr.get_stream(next_slot);
            copy_to_gpu(next_slot, next_stream, next_batch.num_rows);
            slot_rows[next_slot] = next_batch.num_rows;
        }

        // 等待当前 stream 的拷贝完成（kernel 需要数据就绪）
        stream_mgr.synchronize(slot);

        // 确定 filter_col 指针
        int64_t* filter_ptr = nullptr;
        if (use_fused) {
            if (filter_shares_agg >= 0) {
                filter_ptr = dev_av[slot][filter_shares_agg].data();
            } else {
                filter_ptr = dev_fc[slot].data();
            }
        }

        const int64_t* const* dev_av_ptrs_ptr = (slot == 0)
            ? dev_av_ptrs_0.data() : dev_av_ptrs_1.data();
        size_t rows = slot_rows[slot];
        size_t perf_grid = (rows + perf_block - 1) / perf_block;

        // 在当前 stream 上 launch kernel（累加到全局 agg_state）
        if (use_fused) {
            fused_filter_agg_kernel<<<perf_grid, perf_block, 0, stream>>>(
                dev_gk[slot][0].data(),
                filter_ptr,
                filter_value,
                filter_op_int,
                dev_av_ptrs_ptr,
                rows,
                static_cast<int>(num_aggs),
                dev_agg_kinds.data(),
                gmin, value_range,
                dev_perf_state.data(),                    // agg_count 段
                dev_perf_state.data() + sub_size,         // agg_sum 段
                dev_perf_state.data() + 2 * sub_size,     // agg_min 段
                dev_perf_state.data() + 3 * sub_size,     // agg_max 段
                dev_perf_present.data());
        } else {
            perfect_hash_agg_kernel<<<perf_grid, perf_block, 0, stream>>>(
                dev_gk[slot][0].data(),
                dev_av_ptrs_ptr,
                rows,
                static_cast<int>(num_aggs),
                dev_agg_kinds.data(),
                gmin, value_range,
                dev_perf_state.data(),
                dev_perf_present.data());
        }
    }
    // 等待所有 stream 完成
    stream_mgr.synchronize_all();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // ===== 8. 紧凑化并输出 =====
    // Task 4: 用线程专属 stream 避免跨查询阻塞
    cudaStream_t compact_stream = stream_mgr.get_stream(0);
    GpuBuffer<int64_t> dev_out_keys(value_range);
    GpuBuffer<int64_t> dev_out_count(value_range * num_aggs);
    GpuBuffer<int64_t> dev_out_sum(value_range * num_aggs);
    GpuBuffer<int64_t> dev_out_min(value_range * num_aggs);
    GpuBuffer<int64_t> dev_out_max(value_range * num_aggs);
    GpuBuffer<int> dev_num_groups(1);
    cudaMemsetAsync(dev_num_groups.data(), 0, sizeof(int), compact_stream);

    int compact_grid = static_cast<int>(
        (value_range + perf_block - 1) / perf_block);
    compact_perfect_kernel<<<compact_grid, perf_block, 0, compact_stream>>>(
        dev_perf_state.data(),
        dev_perf_present.data(),
        value_range,
        static_cast<int>(num_aggs),
        gmin,
        dev_out_keys.data(),
        dev_out_count.data(),
        dev_out_sum.data(),
        dev_out_min.data(),
        dev_out_max.data(),
        dev_num_groups.data());
    // Task 4: stream 级同步，不阻塞其他并发查询
    cudaStreamSynchronize(compact_stream);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    int host_num_groups = 0;
    cudaMemcpyAsync(&host_num_groups, dev_num_groups.data(), sizeof(int),
                   cudaMemcpyDeviceToHost, compact_stream);
    cudaStreamSynchronize(compact_stream);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    if (host_num_groups == 0) {
        done_ = true;
        return Batch();
    }

    std::vector<int64_t> host_out_keys(host_num_groups);
    std::vector<int64_t> host_out_count(static_cast<size_t>(host_num_groups) * num_aggs);
    std::vector<int64_t> host_out_sum(static_cast<size_t>(host_num_groups) * num_aggs);
    std::vector<int64_t> host_out_min(static_cast<size_t>(host_num_groups) * num_aggs);
    std::vector<int64_t> host_out_max(static_cast<size_t>(host_num_groups) * num_aggs);

    cudaMemcpy(host_out_keys.data(), dev_out_keys.data(),
               static_cast<size_t>(host_num_groups) * sizeof(int64_t),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(host_out_count.data(), dev_out_count.data(),
               static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(host_out_sum.data(), dev_out_sum.data(),
               static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(host_out_min.data(), dev_out_min.data(),
               static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();
    cudaMemcpy(host_out_max.data(), dev_out_max.data(),
               static_cast<size_t>(host_num_groups) * num_aggs * sizeof(int64_t),
               cudaMemcpyDeviceToHost);
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 构建输出 Batch
    size_t num_groups = static_cast<size_t>(host_num_groups);
    std::vector<std::unique_ptr<Column>> owned;
    std::vector<Column*> col_ptrs;

    // group_by 列（标量聚合无此列，跳过）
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
                    case AggFunc::AVG:   break;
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

// ===================== Task 2 (gpu-kernel-warp-optimize): Q1 标量聚合走 CUB =====================
// 纯标量聚合（无 GROUP BY 无 Filter，如 SELECT SUM(amount), COUNT(*) FROM orders）
// 改用 cub::DeviceReduce::Sum/Min/Max 替代 perfect_hash_agg_kernel 的 atomicAdd 争用。
//
// 策略：先把整列数据拷到 GPU（逐 chunk 拷到连续 buffer），再对完整 buffer 做 1 次 CUB
// reduction。相比"逐 chunk CUB + host 累加"，减少了 kernel launch 次数（从 chunks*aggs
// 降到 aggs），且 CUB 对大数组 reduction 的层级归约（向量化→Warp Shuffle→Shared Memory）
// 远优于 10M 次 atomicAdd 到同一 slot 的串行化。
//
// COUNT(*) 直接用行数（无需 reduction），AVG = SUM/COUNT 在 host 端计算。
Batch GpuAggOperator::next_scalar_cub_chunk_pipelined() {
    scalar_cub_fellback_ = false;
    const size_t num_aggs = agg_funcs_.size();

    // ===== 1. 检测 child 类型：必须是 GpuScanOperator（无 Filter）=====
    GpuScanOperator* scan_op = dynamic_cast<GpuScanOperator*>(child_.get());
    if (!scan_op) {
        scalar_cub_fellback_ = true;
        return Batch();
    }

    const Schema& scan_schema = scan_op->output_schema();

    // ===== 2. 查找 agg col 索引，验证 agg 参数是列引用 =====
    std::vector<int> agg_col_idx(num_aggs, -1);
    for (size_t a = 0; a < num_aggs; a++) {
        if (agg_funcs_[a] == AggFunc::COUNT) continue;
        const auto& arg = *agg_args_[a];
        if (arg.kind != Expr::COLUMN_REF) {
            scalar_cub_fellback_ = true;
            return Batch();
        }
        agg_col_idx[a] = find_column_in_schema(scan_schema, arg.name);
        if (agg_col_idx[a] < 0) {
            scalar_cub_fellback_ = true;
            return Batch();
        }
    }

    // ===== 3. 识别唯一列（多 agg 共享同一列时只拷贝一次，如 Q1 的 amount）=====
    std::vector<int> slot_col_idx;       // slot -> scan_schema col_idx
    std::vector<int> agg_to_slot(num_aggs, -1);  // agg -> slot
    for (size_t a = 0; a < num_aggs; a++) {
        if (agg_funcs_[a] == AggFunc::COUNT) continue;
        int cidx = agg_col_idx[a];
        int slot = -1;
        for (size_t s = 0; s < slot_col_idx.size(); s++) {
            if (slot_col_idx[s] == cidx) {
                slot = static_cast<int>(s);
                break;
            }
        }
        if (slot < 0) {
            slot = static_cast<int>(slot_col_idx.size());
            slot_col_idx.push_back(cidx);
        }
        agg_to_slot[a] = slot;
    }
    size_t num_unique_cols = slot_col_idx.size();

    // ===== 4. 扫描所有 chunk 计算总行数 =====
    scan_op->reset();
    size_t total_rows = 0;
    while (true) {
        Batch b = scan_op->next();
        if (b.empty()) break;
        total_rows += b.num_rows;
    }
    scan_op->reset();

    // ===== 5. 空输入处理：返回 1 行，COUNT=0，SUM=0，MIN/MAX 为默认极值 =====
    if (total_rows == 0) {
        std::vector<std::unique_ptr<Column>> owned;
        std::vector<Column*> col_ptrs;
        for (size_t a = 0; a < num_aggs; a++) {
            if (agg_funcs_[a] == AggFunc::AVG) {
                auto c = std::make_unique<DoubleColumn>();
                c->append(0.0);
                col_ptrs.push_back(c.get());
                owned.push_back(std::move(c));
            } else {
                auto c = std::make_unique<Int64Column>();
                int64_t v = 0;
                switch (agg_funcs_[a]) {
                    case AggFunc::COUNT: v = 0; break;
                    case AggFunc::SUM:   v = 0; break;
                    case AggFunc::MIN:   v = INT64_MAX; break;
                    case AggFunc::MAX:   v = INT64_MIN; break;
                    case AggFunc::AVG:   break;
                }
                c->append(v);
                col_ptrs.push_back(c.get());
                owned.push_back(std::move(c));
            }
        }
        Batch out;
        out.num_rows = 1;
        out.columns = std::move(col_ptrs);
        out.schema = output_schema_;
        out.owned = std::move(owned);
        done_ = true;
        return out;
    }

    // ===== 6. 分配 GPU buffer + CUB 临时存储 =====
    auto& stream_mgr = GpuStreamManager::instance();
    cudaStream_t stream = stream_mgr.get_stream(0);

    // ===== Task 3 (gpu-data-residency): 检测列是否已驻留 GpuBufferPool =====
    // 若 scan 启用了驻留且所有 agg 列已在池中（hot），直接用 GPU 指针做 CUB
    // reduction，跳过 chunk 逐批 H2D（数据已在 GPU，整列处理更快）。
    // scan_op->next() 在首次调用时已触发 ensure_resident() 把 INT64 列加载入池。
    bool use_resident = false;
    std::vector<int64_t*> col_gpu_ptrs(num_unique_cols, nullptr);
    if (scan_op->use_residency()) {
        uint32_t table_id = scan_op->table_id();
        bool all_resident = true;
        for (size_t s = 0; s < num_unique_cols; s++) {
            uint32_t col_id = static_cast<uint32_t>(slot_col_idx[s]);
            col_gpu_ptrs[s] = GpuBufferPool::instance().get_column_gpu_ptr(
                table_id, col_id);
            if (col_gpu_ptrs[s] == nullptr) {
                all_resident = false;
                break;
            }
        }
        use_resident = all_resident;
    }

    // 非驻留路径：分配自己的 GPU buffer，逐 chunk H2D 拼接成完整数组
    // Task 4: 在线程专属 stream 上分配，避免 cudaDeviceSynchronize 阻塞其他并发查询
    std::vector<GpuBuffer<int64_t>> dev_cols;
    PinnedHostBuffer<int64_t> host_staging(Chunk::kMaxRows);
    if (!use_resident) {
        dev_cols.resize(num_unique_cols);
        for (size_t s = 0; s < num_unique_cols; s++) {
            dev_cols[s] = GpuBuffer<int64_t>(total_rows, stream);
            col_gpu_ptrs[s] = dev_cols[s].data();
        }
    }

    // CUB 临时存储：按完整 total_rows 查询大小
    size_t temp_bytes = 0;
    cudaError_t cub_err = gpu_reduce_temp_size_max(
        static_cast<int>(total_rows), &temp_bytes);
    if (cub_err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUB temp size query failed: ") + cudaGetErrorString(cub_err));
    }
    GpuBuffer<char> dev_temp(temp_bytes, stream);
    GpuBuffer<int64_t> dev_out(1, stream);

    // Task 4: 分配在线程 stream 上，后续使用也在同 stream，无需 device 级同步
    // 只需确保分配完成后再发起后续 stream 操作（同 stream 内自动有序）

    // ===== 7. 逐 chunk 拷贝列数据到 GPU buffer（带 offset）=====
    // 仅非驻留路径需要：每个 chunk 的列数据拷到 dev_cols[slot] 的连续 offset 位置，
    // 所有 chunk 拼成完整数组后做 1 次 CUB reduction。
    // 驻留路径跳过此步（数据已在 GpuBufferPool 中）。
    if (!use_resident) {
        size_t offset = 0;
        while (true) {
            Batch b = scan_op->next();
            if (b.empty()) break;
            size_t rows = b.num_rows;

            for (size_t s = 0; s < num_unique_cols; s++) {
                int cidx = slot_col_idx[s];
                const Column* col = b.columns[cidx];
                if (col->type() == TypeId::INT64) {
                    const int64_t* src = static_cast<const Int64Column*>(col)->data();
                    cudaMemcpyAsync(col_gpu_ptrs[s] + offset, src,
                                   rows * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream);
                } else if (col->type() == TypeId::INT32) {
                    // int32 → int64 转换到 pinned buffer 再拷 GPU
                    const int32_t* src = static_cast<const Int32Column*>(col)->data();
                    int64_t* staging = host_staging.data();
                    for (size_t i = 0; i < rows; i++) staging[i] = src[i];
                    cudaMemcpyAsync(col_gpu_ptrs[s] + offset, staging,
                                   rows * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream);
                } else {
                    int64_t* staging = host_staging.data();
                    for (size_t i = 0; i < rows; i++) staging[i] = column_as_int64(col, i);
                    cudaMemcpyAsync(col_gpu_ptrs[s] + offset, staging,
                                   rows * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream);
                }
            }
            offset += rows;
        }
        LIGHTNINGDB_CHECK_CUDA_ERROR();

        // 等待所有 H2D 拷贝完成
        stream_mgr.synchronize(0);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
    }

    // ===== 8. 对每个 agg 做 CUB reduction（对完整 buffer 做 1 次）=====
    // 驻留路径用 col_gpu_ptrs[slot]（指向 GpuBufferPool 的 GPU 内存），
    // 非驻留路径用 col_gpu_ptrs[slot]（指向 dev_cols[s] 的 GPU 内存）。
    int64_t total_count = static_cast<int64_t>(total_rows);
    std::vector<int64_t> result_sum(num_aggs, 0);
    std::vector<int64_t> result_min(num_aggs, INT64_MAX);
    std::vector<int64_t> result_max(num_aggs, INT64_MIN);

    int n = static_cast<int>(total_rows);
    for (size_t a = 0; a < num_aggs; a++) {
        if (agg_funcs_[a] == AggFunc::COUNT) continue;

        int slot = agg_to_slot[a];
        int64_t partial = 0;

        if (agg_funcs_[a] == AggFunc::SUM || agg_funcs_[a] == AggFunc::AVG) {
            // SUM / AVG 都需要求和（AVG 最后除以 COUNT）
            cudaError_t err = gpu_reduce_sum(col_gpu_ptrs[slot], dev_out.data(), n,
                                             dev_temp.data(), temp_bytes, stream);
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("CUB gpu_reduce_sum failed: ") + cudaGetErrorString(err));
            }
            stream_mgr.synchronize(0);
            cudaMemcpy(&partial, dev_out.data(), sizeof(int64_t),
                       cudaMemcpyDeviceToHost);
            LIGHTNINGDB_CHECK_CUDA_ERROR();
            result_sum[a] = partial;
        } else if (agg_funcs_[a] == AggFunc::MIN) {
            cudaError_t err = gpu_reduce_min(col_gpu_ptrs[slot], dev_out.data(), n,
                                             dev_temp.data(), temp_bytes, stream);
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("CUB gpu_reduce_min failed: ") + cudaGetErrorString(err));
            }
            stream_mgr.synchronize(0);
            cudaMemcpy(&partial, dev_out.data(), sizeof(int64_t),
                       cudaMemcpyDeviceToHost);
            LIGHTNINGDB_CHECK_CUDA_ERROR();
            result_min[a] = partial;
        } else if (agg_funcs_[a] == AggFunc::MAX) {
            cudaError_t err = gpu_reduce_max(col_gpu_ptrs[slot], dev_out.data(), n,
                                             dev_temp.data(), temp_bytes, stream);
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("CUB gpu_reduce_max failed: ") + cudaGetErrorString(err));
            }
            stream_mgr.synchronize(0);
            cudaMemcpy(&partial, dev_out.data(), sizeof(int64_t),
                       cudaMemcpyDeviceToHost);
            LIGHTNINGDB_CHECK_CUDA_ERROR();
            result_max[a] = partial;
        }
    }

    // ===== 9. 构建输出 Batch（1 行结果，无 GROUP BY 列）=====
    std::vector<std::unique_ptr<Column>> owned;
    std::vector<Column*> col_ptrs;

    for (size_t a = 0; a < num_aggs; a++) {
        bool is_avg = (agg_funcs_[a] == AggFunc::AVG);
        if (is_avg) {
            auto c = std::make_unique<DoubleColumn>();
            c->reserve(1);
            int64_t cnt = total_count;
            int64_t sm = result_sum[a];
            c->append(cnt > 0 ? static_cast<double>(sm) / static_cast<double>(cnt) : 0.0);
            col_ptrs.push_back(c.get());
            owned.push_back(std::move(c));
        } else {
            auto c = std::make_unique<Int64Column>();
            c->reserve(1);
            int64_t v = 0;
            switch (agg_funcs_[a]) {
                case AggFunc::SUM:   v = result_sum[a]; break;
                case AggFunc::COUNT: v = total_count; break;
                case AggFunc::MIN:   v = result_min[a]; break;
                case AggFunc::MAX:   v = result_max[a]; break;
                case AggFunc::AVG:   break;
            }
            c->append(v);
            col_ptrs.push_back(c.get());
            owned.push_back(std::move(c));
        }
    }

    Batch out;
    out.num_rows = 1;
    out.columns = std::move(col_ptrs);
    out.schema = output_schema_;
    out.owned = std::move(owned);
    done_ = true;
    return out;
}

}  // namespace lightningdb
