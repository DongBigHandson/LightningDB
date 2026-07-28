#pragma once

// ============================================================
// agg_kernels.cuh —— GPU 聚合优化 kernel（Perfect Hash 路径）
//
// 当 GROUP BY 列值域（max - min + 1）紧凑且 ≤ 2^20 时，
// 用扁平数组 agg_state[(key-min)*num_aggs+a] 替代开放寻址 hash table，
// 消除所有 atomicCAS 冲突（不同 key 必落不同 slot）。
//
// agg_kinds 枚举（与 gpu_agg_operator.cu 一致）：
//   0=SUM, 1=COUNT, 2=AVG, 3=MIN, 4=MAX
// ============================================================

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "gpu/kernels/filter_kernels.cuh"  // CompareOp 枚举，Fused 路径谓词判断用

namespace lightningdb {

// int64_t 原子加法辅助。
// CUDA 内置 atomicAdd 不直接支持 signed int64，需通过 unsigned long long 中转。
// 注：此函数同时供 Baseline 路径（gpu_agg_operator.cu）与本文件 Perfect 路径复用。
__device__ __forceinline__ int64_t atomicAdd_i64(int64_t* addr, int64_t val) {
    unsigned long long* ull_addr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long ull_val = static_cast<unsigned long long>(val);
    unsigned long long old = atomicAdd(ull_addr, ull_val);
    return static_cast<int64_t>(old);
}

// ============================================================
// Task 1 (gpu-kernel-warp-optimize): Warp 级归约原语
// ============================================================

// warp 内 int64 归约（用 __shfl_down_sync）
// 5 轮 __shfl_down_sync，把 warp 内 32 个 thread 的 val 归约到 lane 0。
// 调用后 lane 0 持有 warp 内所有 thread 的 val 之和；其他 lane 的值为部分和（不应被使用）。
// mask 参数用于指定参与归约的 lane（默认 0xffffffff = 全 warp）。
// 注：int64 通过 unsigned long long 中转 __shfl_down_sync（CUDA shfl 原生支持 32/64 bit）。
__device__ __forceinline__ int64_t warp_reduce_sum_i64(int64_t val, unsigned mask = 0xffffffff) {
    // int64_t 直接用 __shfl_down_sync（CUDA 支持 64-bit shuffle）
    val += __shfl_down_sync(mask, val, 16);
    val += __shfl_down_sync(mask, val, 8);
    val += __shfl_down_sync(mask, val, 4);
    val += __shfl_down_sync(mask, val, 2);
    val += __shfl_down_sync(mask, val, 1);
    return val;
}

// Warp 级聚合 atomicAdd（处理 warp 内不同 slot 的情况）
//
// 每个 thread 贡献 val 到 base[slot * stride + col_offset]。
// warp 内相同 slot 的 thread 先用 shuffle 累加，再由 leader thread 做 1 次 atomicAdd。
// atomic 次数从 32 降到 (warp 内 unique slot 数)，对同一 slot 多 thread 的场景优化明显。
//
// slot < 0 表示该 thread 不参与（如未通过 filter / 越界 / i >= num_rows），
// 不贡献值也不发起 atomic。
//
// 算法：迭代式 leader 选举
//   1. Fast path：若所有 active thread 的 slot 都与 lane 0 一致（含全 inactive 退化情况），
//      直接做 1 轮 warp_reduce_sum_i64 + 1 次 atomicAdd（32x 加速）。
//   2. Slow path：每轮用 __ballot_sync 找到最低 lane 的 active thread 作为 leader，
//      用 __ballot_sync 找出 warp 内所有 slot == leader_slot 的 active thread，
//      对匹配 thread 的 val 做 warp 级归约（非匹配 thread 贡献 0），
//      leader 做一次 atomicAdd，标记匹配 thread 为 done，进入下一轮。
//   3. 最多 32 轮（warp 最多 32 个 unique slot）。
//
// 正确性保证：
//   - warp 边界：所有 32 个 thread 都参与 sync 原语（mask=0xffffffff），
//     不通过 early return 造成 warp divergence；越界 thread 用 slot=-1 标记不参与。
//   - slot 不一致：slow path 每轮只归约相同 slot 的 thread，不同 slot 分轮处理。
//   - 负数处理：int64 加法对负数正确（用 unsigned long long 中转 atomicAdd）。
//
// 性能：
//   - 全 warp 同 slot（如标量聚合 value_range=1）：fast path，1 轮 + 1 atomic（32x 加速）
//   - 全 warp 不同 slot：slow path 32 轮 + 32 atomic（与原方案持平，overhead 可忽略）
//   - 部分冲突：按 unique slot 数线性减少 atomic
__device__ __forceinline__ void warp_aggregated_atomicAdd_i64(
    int64_t* base, int64_t slot, int64_t val, int64_t stride, int col_offset) {

    int lane = threadIdx.x & 31;
    unsigned mask = 0xffffffff;

    // 不参与的 thread（slot < 0）：val 置 0，不发起 atomic
    int64_t my_val = (slot >= 0) ? val : 0;
    bool active = (slot >= 0);

    // Fast path：所有 active thread 的 slot 都与 lane 0 一致
    //（含全 inactive 的退化情况：__all_sync 全 true，但 active=false 不发 atomic）
    // 注意：__all_sync 返回 true 仅当 lane 0 active（否则 active thread 的 slot != -1 = lane0_slot）
    int64_t lane0_slot = __shfl_sync(mask, slot, 0);
    if (__all_sync(mask, !active || slot == lane0_slot)) {
        // 所有 thread 都参与 warp 归约（inactive 贡献 my_val=0），避免 warp divergence
        int64_t sum = warp_reduce_sum_i64(my_val, mask);
        // 仅 lane 0 且 active 时发起 atomic（lane 0 在 fast path 必为 active）
        if (lane == 0 && active) {
            atomicAdd_i64(&base[lane0_slot * stride + col_offset], sum);
        }
        return;
    }

    // Slow path：迭代式 leader 选举，每轮处理一个 unique slot
    #pragma unroll 32
    for (int iter = 0; iter < 32; iter++) {
        unsigned active_mask = __ballot_sync(mask, active);
        if (active_mask == 0) break;  // uniform 条件，所有 thread 同时 break

        int leader = __ffs(active_mask) - 1;  // uniform
        int64_t leader_slot = __shfl_sync(mask, slot, leader);  // uniform

        // 对匹配 thread 的 val 做 warp 级归约（非匹配贡献 0）
        int64_t contribution = (active && slot == leader_slot) ? my_val : 0;
        // 所有 thread 都参与 warp 归约（非匹配贡献 0），避免 divergence
        int64_t sum = warp_reduce_sum_i64(contribution, mask);
        // sum 在 lane 0 有效，广播给所有 thread（必须在 if 外调用，避免 divergence）
        int64_t total = __shfl_sync(mask, sum, 0);

        // 仅 leader 做 atomicAdd（非 sync 原语，divergence 安全）
        if (lane == leader) {
            atomicAdd_i64(&base[leader_slot * stride + col_offset], total);
        }

        // 标记匹配 thread 为 done（非 sync 原语，divergence 安全）
        if (active && slot == leader_slot) {
            active = false;
        }
    }
}

// ============================================================
// init_perfect_state_kernel
// 初始化 Perfect 路径的聚合状态。
//
// agg_state 内存布局：4 段连续子数组，各 sub_size = value_range * num_aggs
//   [0 .. sub_size)                        -> count
//   [sub_size .. 2*sub_size)               -> sum
//   [2*sub_size .. 3*sub_size)             -> min   (初始 INT64_MAX)
//   [3*sub_size .. 4*sub_size)             -> max   (初始 INT64_MIN)
// present[value_range]：标记某 key 是否出现，初始 0
// ============================================================
__global__ void init_perfect_state_kernel(
    int64_t* __restrict__ agg_state,
    int* __restrict__ present,
    int64_t sub_size,      // value_range * num_aggs
    int64_t value_range)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < sub_size) {
        agg_state[idx]                 = 0;          // count
        agg_state[idx + sub_size]      = 0;          // sum
        agg_state[idx + 2 * sub_size]  = INT64_MAX;  // min
        agg_state[idx + 3 * sub_size]  = INT64_MIN;  // max
    }
    if (idx < value_range) {
        present[idx] = 0;
    }
}

// ============================================================
// perfect_hash_agg_kernel
// 每个 thread 处理一行，按 (group_keys[i] - min_key) 直接索引累加。
//
// 不同 key 落不同 slot，无需 atomicCAS 插入；
// 同一 key 的不同行可能被不同 thread 处理，故 SUM/COUNT/AVG 仍用 atomicAdd，
// MIN/MAX 用 atomicMin/atomicMax——但因无冲突链路，性能远优于 Baseline。
//
// Task 1 (gpu-kernel-warp-optimize): SUM/COUNT/AVG 改用 warp 级聚合 atomicAdd。
// warp 内相同 slot 的 thread 先用 __shfl_down_sync 归约，再由 leader 做 1 次 atomicAdd，
// atomic 次数从 32 降到 (warp 内 unique slot 数)。
// MIN/MAX 保持 per-thread atomicMin/atomicMax（无法用 sum 归约）。
//
// 参数：
//   group_keys     - GROUP BY 列（device）
//   agg_value_cols - 每个 agg 的输入列指针数组（device），COUNT 可为 nullptr
//   num_rows       - 行数
//   num_aggs       - 聚合函数个数
//   agg_kinds      - 聚合函数类型数组（device）
//   min_key        - GROUP BY 列最小值
//   value_range    - 值域大小 = max - min + 1
//   agg_state      - 聚合状态扁平数组（布局见 init_perfect_state_kernel）
//   present        - key 出现标记数组
// ============================================================
__global__ void perfect_hash_agg_kernel(
    const int64_t* __restrict__ group_keys,
    const int64_t* const* __restrict__ agg_value_cols,
    size_t num_rows,
    int num_aggs,
    const int* __restrict__ agg_kinds,
    int64_t min_key,
    int64_t value_range,
    int64_t* __restrict__ agg_state,
    int* __restrict__ present)
{
    int64_t sub_size = value_range * num_aggs;
    int64_t* count_arr = agg_state;
    int64_t* sum_arr   = agg_state + sub_size;
    int64_t* min_arr   = agg_state + 2 * sub_size;
    int64_t* max_arr   = agg_state + 3 * sub_size;

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    // 越界 thread：slot 设为 -1，warp_aggregated_atomicAdd_i64 会忽略
    //（不 early return，保持 warp 内所有 thread 参与 sync 原语）
    int64_t slot = -1;
    if (i < num_rows) {
        int64_t key = group_keys[i];
        slot = key - min_key;
        // 越界保护（理论上 min/max 已探测，不应发生；防御性编程）
        if (slot < 0 || slot >= value_range) slot = -1;
    }

    // 标记该 key 已出现（多 thread 写同一值 1，atomicExch 保证安全）
    if (slot >= 0) {
        atomicExch(&present[slot], 1);
    }

    // 对每个 agg 累加到对应子数组
    for (int a = 0; a < num_aggs; a++) {
        int kind = agg_kinds[a];
        int64_t val = 1;  // COUNT(*) 默认值
        if (kind != 1 && agg_value_cols[a] != nullptr && i < num_rows) {
            val = agg_value_cols[a][i];
        }
        int64_t idx = slot * num_aggs + a;
        if (kind == 1) {            // COUNT: warp 聚合 atomicAdd
            warp_aggregated_atomicAdd_i64(count_arr, slot, 1, num_aggs, a);
        } else if (kind == 0) {     // SUM: warp 聚合 atomicAdd
            warp_aggregated_atomicAdd_i64(sum_arr, slot, val, num_aggs, a);
        } else if (kind == 2) {     // AVG: 同时累加 count 与 sum（均走 warp 聚合）
            warp_aggregated_atomicAdd_i64(count_arr, slot, 1, num_aggs, a);
            warp_aggregated_atomicAdd_i64(sum_arr, slot, val, num_aggs, a);
        } else if (kind == 3) {     // MIN: 保持 per-thread atomicMin（无法 sum 归约）
            if (slot >= 0) atomicMin(&min_arr[idx], val);
        } else if (kind == 4) {     // MAX: 保持 per-thread atomicMax
            if (slot >= 0) atomicMax(&max_arr[idx], val);
        }
    }
}

// ============================================================
// reduce_minmax_kernel
// 单次 launch 求整列的 min/max（用 shared memory + 跨 block atomic 归约）。
//
// 用法：先把 out_min 初始化为 INT64_MAX、out_max 初始化为 INT64_MIN，
//       launch 后 CPU 取回。
// block_size 建议 256；grid stride loop 处理多行。
// ============================================================
__global__ void reduce_minmax_kernel(
    const int64_t* __restrict__ keys,
    size_t n,
    int64_t* __restrict__ out_min,
    int64_t* __restrict__ out_max)
{
    extern __shared__ char smem[];
    int64_t* smin = reinterpret_cast<int64_t*>(smem);          // [blockDim.x]
    int64_t* smax = smin + blockDim.x;

    int tid = threadIdx.x;
    int64_t local_min = INT64_MAX;
    int64_t local_max = INT64_MIN;

    // grid stride loop：每个 thread 处理多行
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
         i < n; i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        int64_t v = keys[i];
        local_min = min(local_min, v);
        local_max = max(local_max, v);
    }

    smin[tid] = local_min;
    smax[tid] = local_max;
    __syncthreads();

    // block 内归约（经典二叉树 reduction）
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smin[tid] = min(smin[tid], smin[tid + s]);
            smax[tid] = max(smax[tid], smax[tid + s]);
        }
        __syncthreads();
    }

    // block 结果通过 atomic 归约到 global
    if (tid == 0) {
        atomicMin(out_min, smin[0]);
        atomicMax(out_max, smax[0]);
    }
}

// ============================================================
// compact_perfect_kernel
// 把 agg_state 中 present[slot]=1 的 slot 紧凑输出为结果行。
//
// 输出布局与 Baseline 的 compact_agg_kernel 一致：
//   out_keys[g]         = min_key + slot
//   out_count[g*a+a]    = count 子数组对应值
//   out_sum/out_min/out_max 同理
// 这样 next() 末尾的输出构建逻辑可完全复用。
// ============================================================
__global__ void compact_perfect_kernel(
    const int64_t* __restrict__ agg_state,
    const int* __restrict__ present,
    int64_t value_range,
    int num_aggs,
    int64_t min_key,
    // 输出
    int64_t* __restrict__ out_keys,
    int64_t* __restrict__ out_count,
    int64_t* __restrict__ out_sum,
    int64_t* __restrict__ out_min,
    int64_t* __restrict__ out_max,
    int* __restrict__ num_groups_out)
{
    int64_t slot = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (slot >= value_range) return;

    if (present[slot] != 0) {
        int out_idx = atomicAdd(num_groups_out, 1);
        out_keys[out_idx] = min_key + slot;
        int64_t sub_size = value_range * num_aggs;
        for (int a = 0; a < num_aggs; a++) {
            int64_t src = slot * num_aggs + a;
            int64_t dst = static_cast<int64_t>(out_idx) * num_aggs + a;
            out_count[dst] = agg_state[src];                       // count
            out_sum[dst]   = agg_state[src + sub_size];            // sum
            out_min[dst]   = agg_state[src + 2 * sub_size];        // min
            out_max[dst]   = agg_state[src + 3 * sub_size];        // max
        }
    }
}

// ============================================================
// fused_filter_agg_kernel
// 单 kernel 完成"过滤 + Perfect Hash 聚合"，数据只进 GPU 一次。
//
// 与 perfect_hash_agg_kernel 的区别：每个 thread 先判断谓词，
// 不通过的行 slot 设为 -1（不参与累加），通过的行才累加到 Perfect state。
//
// Task 1 (gpu-kernel-warp-optimize): SUM/COUNT/AVG 改用 warp 级聚合 atomicAdd。
// warp 内相同 slot 的 thread 先用 __shfl_down_sync 归约，再由 leader 做 1 次 atomicAdd。
// MIN/MAX 保持 per-thread atomicMin/atomicMax（无法用 sum 归约）。
//
// 参数：
//   group_keys      - GROUP BY 列（device）
//   filter_col      - 谓词列（device，int64）
//   filter_value    - 谓词比较值（int64）
//   filter_op       - 比较运算符（CompareOp 枚举值：0=EQ,1=NE,2=LT,3=GT,4=LE,5=GE）
//   agg_value_cols  - 每个 agg 的输入列指针数组（device），COUNT 可为 nullptr
//   num_rows        - 行数
//   num_aggs        - 聚合函数个数
//   agg_kinds       - 聚合函数类型数组（device）
//   min_key         - GROUP BY 列最小值
//   value_range     - 值域大小 = max - min + 1
//   agg_count/sum/min/max - Perfect state 的 4 段子数组（与 init_perfect_state_kernel 布局一致）
//   present         - key 出现标记数组
//
// 注意：filter_col 和 agg_value_cols 可能指向同一列
//       （Q3 中 amount 既是 filter 列又是 SUM 参数），kernel 内部直接读，不做特殊处理。
// ============================================================
__global__ void fused_filter_agg_kernel(
    const int64_t* __restrict__ group_keys,
    const int64_t* __restrict__ filter_col,
    int64_t filter_value,
    int filter_op,
    const int64_t* const* __restrict__ agg_value_cols,
    size_t num_rows,
    int num_aggs,
    const int* __restrict__ agg_kinds,
    int64_t min_key,
    int64_t value_range,
    int64_t* __restrict__ agg_count,
    int64_t* __restrict__ agg_sum,
    int64_t* __restrict__ agg_min,
    int64_t* __restrict__ agg_max,
    int* __restrict__ present)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    // 越界 / 未通过 filter 的 thread：slot 设为 -1，warp_aggregated_atomicAdd_i64 会忽略
    //（不 early return，保持 warp 内所有 thread 参与 sync 原语）
    int64_t slot = -1;
    if (i < num_rows) {
        // 1. 谓词判断
        int64_t filter_val = filter_col[i];
        bool pass = false;
        switch (static_cast<CompareOp>(filter_op)) {
            case CompareOp::EQ: pass = (filter_val == filter_value); break;
            case CompareOp::NE: pass = (filter_val != filter_value); break;
            case CompareOp::LT: pass = (filter_val <  filter_value); break;
            case CompareOp::GT: pass = (filter_val >  filter_value); break;
            case CompareOp::LE: pass = (filter_val <= filter_value); break;
            case CompareOp::GE: pass = (filter_val >= filter_value); break;
        }
        if (pass) {
            // 2. 通过的行：按 Perfect Hash 累加
            int64_t key = group_keys[i];
            slot = key - min_key;
            // 越界保护
            if (slot < 0 || slot >= value_range) slot = -1;
        }
    }

    // 标记该 key 已出现
    if (slot >= 0) {
        atomicExch(&present[slot], 1);
    }

    // 3. 对每个 agg 累加到对应子数组（复用 perfect_hash_agg_kernel 的累加逻辑）
    for (int a = 0; a < num_aggs; a++) {
        int kind = agg_kinds[a];
        int64_t val = 1;  // COUNT(*) 默认值
        if (kind != 1 && agg_value_cols[a] != nullptr && i < num_rows) {
            val = agg_value_cols[a][i];
        }
        int64_t idx = slot * num_aggs + a;
        if (kind == 1) {            // COUNT: warp 聚合 atomicAdd
            warp_aggregated_atomicAdd_i64(agg_count, slot, 1, num_aggs, a);
        } else if (kind == 0) {     // SUM: warp 聚合 atomicAdd
            warp_aggregated_atomicAdd_i64(agg_sum, slot, val, num_aggs, a);
        } else if (kind == 2) {     // AVG: 同时累加 count 与 sum（均走 warp 聚合）
            warp_aggregated_atomicAdd_i64(agg_count, slot, 1, num_aggs, a);
            warp_aggregated_atomicAdd_i64(agg_sum, slot, val, num_aggs, a);
        } else if (kind == 3) {     // MIN: 保持 per-thread atomicMin
            if (slot >= 0) atomicMin(&agg_min[idx], val);
        } else if (kind == 4) {     // MAX: 保持 per-thread atomicMax
            if (slot >= 0) atomicMax(&agg_max[idx], val);
        }
    }
}

// ============================================================
// Task 3: 多输出 Buffer 路径（降低 atomicAdd 跨 block 争用）
//
// 思路：每个 thread block 持有独立的输出 buffer 区域，
// 不同 block 写不同 buffer 互不干扰，最后由 reduce_multi_buffer_kernel 合并。
// 同 block 内的 thread 仍用 atomicAdd（同 block 不同 thread 可能处理相同 key），
// 但 block 内 thread 数（256）远小于总 thread 数，争用大幅降低。
//
// multi_state 内存布局（与单 buffer 一致，4 段连续子数组）：
//   [0 .. seg_stride)                            -> count  (num_blocks * buffers_stride)
//   [seg_stride .. 2*seg_stride)                 -> sum
//   [2*seg_stride .. 3*seg_stride)               -> min    (初始 INT64_MAX)
//   [3*seg_stride .. 4*seg_stride)               -> max    (初始 INT64_MIN)
// 其中 seg_stride = num_blocks * buffers_stride，buffers_stride = value_range * num_aggs
// present_multi[num_blocks * value_range]
// ============================================================

// 初始化多 buffer 状态（count/sum 置 0，min 置 INT64_MAX，max 置 INT64_MIN）
__global__ void init_multi_buffer_state_kernel(
    int64_t* __restrict__ multi_state,
    int* __restrict__ present_multi,
    int64_t seg_stride,        // num_blocks * value_range * num_aggs（每段大小）
    int64_t total_present)     // num_blocks * value_range
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < seg_stride) {
        multi_state[idx]                    = 0;          // count 段
        multi_state[idx + seg_stride]       = 0;          // sum 段
        multi_state[idx + 2 * seg_stride]   = INT64_MAX;  // min 段
        multi_state[idx + 3 * seg_stride]   = INT64_MIN;  // max 段
    }
    if (idx < total_present) {
        present_multi[idx] = 0;
    }
}

// ============================================================
// perfect_hash_agg_kernel_multibuf
// 多 buffer 版本的 Perfect Hash 聚合 kernel。
//
// 与 perfect_hash_agg_kernel 的区别：
//   - 输出 multi_state（4 段，每段 num_buffers * buffers_stride）
//   - 每个 thread 用 (blockIdx.x % num_buffers) 作为 buffer 索引：
//       idx = (blockIdx.x % num_buffers) * buffers_stride + (key - min_key) * num_aggs + a
//   - 同 buffer 内仍用 atomicAdd（多个 block 可能映射到同一 buffer）
//   - 不同 buffer 之间完全无争用（写不同 buffer 区域）
//
// 通过固定 num_buffers（如 256）控制显存占用，同时将 atomic 争用降低 num_buffers 倍。
//
// 参数：
//   num_buffers     - 独立 buffer 数量（通常 ≤ 256，控制显存与 reduce 开销）
//   buffers_stride  - 每个 buffer 的元素数 = value_range * num_aggs
//   multi_state     - 4 段聚合状态，每段 num_buffers * buffers_stride
//   present_multi   - 每个 buffer 的 key 出现标记，[num_buffers * value_range]
// ============================================================
__global__ void perfect_hash_agg_kernel_multibuf(
    const int64_t* __restrict__ group_keys,
    const int64_t* const* __restrict__ agg_value_cols,
    size_t num_rows,
    int num_aggs,
    const int* __restrict__ agg_kinds,
    int64_t min_key,
    int64_t value_range,
    int num_buffers,
    int64_t buffers_stride,    // = value_range * num_aggs
    int64_t* __restrict__ multi_state,
    int* __restrict__ present_multi)
{
    // 4 段子数组的起始地址（seg_stride = num_buffers * buffers_stride）
    int64_t seg_stride = static_cast<int64_t>(num_buffers) * buffers_stride;
    int64_t* count_arr = multi_state;
    int64_t* sum_arr   = multi_state + seg_stride;
    int64_t* min_arr   = multi_state + 2 * seg_stride;
    int64_t* max_arr   = multi_state + 3 * seg_stride;

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_rows) return;

    int64_t key = group_keys[i];
    int64_t slot = key - min_key;
    if (slot < 0 || slot >= value_range) return;

    // 本 block 映射到的 buffer 索引（取模确保 ≤ num_buffers）
    int64_t buf_idx = static_cast<int64_t>(blockIdx.x) % num_buffers;
    int64_t block_offset = buf_idx * buffers_stride;
    int64_t present_block_offset = buf_idx * value_range;

    // 标记该 key 在本 buffer 已出现
    atomicExch(&present_multi[present_block_offset + slot], 1);

    // 对每个 agg 累加到本 buffer
    for (int a = 0; a < num_aggs; a++) {
        int kind = agg_kinds[a];
        int64_t val = 1;  // COUNT(*) 默认值
        if (kind != 1 && agg_value_cols[a] != nullptr) {
            val = agg_value_cols[a][i];
        }
        int64_t idx = block_offset + slot * num_aggs + a;
        if (kind == 1) {            // COUNT
            atomicAdd_i64(&count_arr[idx], 1);
        } else if (kind == 0) {     // SUM
            atomicAdd_i64(&sum_arr[idx], val);
        } else if (kind == 2) {     // AVG: 同时累加 count 与 sum
            atomicAdd_i64(&count_arr[idx], 1);
            atomicAdd_i64(&sum_arr[idx], val);
        } else if (kind == 3) {     // MIN
            atomicMin(&min_arr[idx], val);
        } else if (kind == 4) {     // MAX
            atomicMax(&max_arr[idx], val);
        }
    }
}

// ============================================================
// fused_filter_agg_kernel_multibuf
// 多 buffer 版本的 Fused Filter+Agg kernel。
//
// 与 fused_filter_agg_kernel 的区别：
//   - 输出 multi_state（4 段，每段 num_buffers * buffers_stride）
//   - 每个 thread 用 (blockIdx.x % num_buffers) 作为 buffer 索引
//   - 不同 buffer 之间完全无争用
// ============================================================
__global__ void fused_filter_agg_kernel_multibuf(
    const int64_t* __restrict__ group_keys,
    const int64_t* __restrict__ filter_col,
    int64_t filter_value,
    int filter_op,
    const int64_t* const* __restrict__ agg_value_cols,
    size_t num_rows,
    int num_aggs,
    const int* __restrict__ agg_kinds,
    int64_t min_key,
    int64_t value_range,
    int num_buffers,
    int64_t buffers_stride,
    int64_t* __restrict__ multi_state,
    int* __restrict__ present_multi)
{
    int64_t seg_stride = static_cast<int64_t>(num_buffers) * buffers_stride;
    int64_t* count_arr = multi_state;
    int64_t* sum_arr   = multi_state + seg_stride;
    int64_t* min_arr   = multi_state + 2 * seg_stride;
    int64_t* max_arr   = multi_state + 3 * seg_stride;

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_rows) return;

    // 1. 谓词判断
    int64_t filter_val = filter_col[i];
    bool pass = false;
    switch (static_cast<CompareOp>(filter_op)) {
        case CompareOp::EQ: pass = (filter_val == filter_value); break;
        case CompareOp::NE: pass = (filter_val != filter_value); break;
        case CompareOp::LT: pass = (filter_val <  filter_value); break;
        case CompareOp::GT: pass = (filter_val >  filter_value); break;
        case CompareOp::LE: pass = (filter_val <= filter_value); break;
        case CompareOp::GE: pass = (filter_val >= filter_value); break;
    }
    if (!pass) return;  // 不通过谓词，跳过该行

    // 2. 通过的行：按 Perfect Hash 累加到本 buffer
    int64_t key = group_keys[i];
    int64_t slot = key - min_key;
    if (slot < 0 || slot >= value_range) return;

    int64_t buf_idx = static_cast<int64_t>(blockIdx.x) % num_buffers;
    int64_t block_offset = buf_idx * buffers_stride;
    int64_t present_block_offset = buf_idx * value_range;
    atomicExch(&present_multi[present_block_offset + slot], 1);

    // 3. 对每个 agg 累加
    for (int a = 0; a < num_aggs; a++) {
        int kind = agg_kinds[a];
        int64_t val = 1;  // COUNT(*) 默认值
        if (kind != 1 && agg_value_cols[a] != nullptr) {
            val = agg_value_cols[a][i];
        }
        int64_t idx = block_offset + slot * num_aggs + a;
        if (kind == 1) {            // COUNT
            atomicAdd_i64(&count_arr[idx], 1);
        } else if (kind == 0) {     // SUM
            atomicAdd_i64(&sum_arr[idx], val);
        } else if (kind == 2) {     // AVG: 同时累加 count 与 sum
            atomicAdd_i64(&count_arr[idx], 1);
            atomicAdd_i64(&sum_arr[idx], val);
        } else if (kind == 3) {     // MIN
            atomicMin(&min_arr[idx], val);
        } else if (kind == 4) {     // MAX
            atomicMax(&max_arr[idx], val);
        }
    }
}

// ============================================================
// reduce_multi_buffer_kernel
// 把 num_buffers 份独立 buffer 合并成 1 份 final_state。
//
// 每个 thread 处理一个 (key_slot, agg) 组合：
//   - 遍历所有 num_buffers，把 multi_state[buf][slot*num_aggs+a] 累加到 final_state[slot*num_aggs+a]
//   - SUM/COUNT/AVG：累加
//   - MIN：取所有 buffer 的 min
//   - MAX：取所有 buffer 的 max
//   - present_final[key_slot] = OR(present_multi[buf][key_slot] for all buf)
//
// multi_state 与 final_state 均为 4 段连续布局（与 init_perfect_state_kernel 一致）：
//   [0 .. sub_size)            -> count
//   [sub_size .. 2*sub_size)   -> sum
//   [2*sub_size .. 3*sub_size) -> min
//   [3*sub_size .. 4*sub_size) -> max
// 其中 multi_state 的 sub_size = num_buffers * value_range * num_aggs，
//      final_state 的 sub_size = value_range * num_aggs
// ============================================================
__global__ void reduce_multi_buffer_kernel(
    const int64_t* __restrict__ multi_state,   // 4 段，每段 num_buffers * value_range * num_aggs
    int num_buffers,
    int64_t value_range,
    int num_aggs,
    const int* __restrict__ agg_kinds,
    int64_t* __restrict__ final_state,         // 4 段，每段 value_range * num_aggs
    const int* __restrict__ present_multi,    // [num_buffers * value_range]
    int* __restrict__ present_final)          // [value_range]
{
    int64_t slot = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_slots = value_range * num_aggs;
    if (slot >= total_slots) return;

    int a = static_cast<int>(slot % num_aggs);
    int64_t key_slot = slot / num_aggs;
    int kind = agg_kinds[a];

    int64_t buf_stride = value_range * num_aggs;             // 每个 buffer 的元素数
    int64_t multi_seg_stride = static_cast<int64_t>(num_buffers) * buf_stride;  // multi_state 4 段间距
    int64_t final_seg_stride = buf_stride;                  // final_state 4 段间距

    const int64_t* multi_count = multi_state;
    const int64_t* multi_sum   = multi_state + multi_seg_stride;
    const int64_t* multi_min   = multi_state + 2 * multi_seg_stride;
    const int64_t* multi_max   = multi_state + 3 * multi_seg_stride;

    int64_t* final_count = final_state;
    int64_t* final_sum   = final_state + final_seg_stride;
    int64_t* final_min   = final_state + 2 * final_seg_stride;
    int64_t* final_max   = final_state + 3 * final_seg_stride;

    if (kind == 1) {  // COUNT
        int64_t sum = 0;
        for (int buf = 0; buf < num_buffers; buf++) {
            sum += multi_count[buf * buf_stride + slot];
        }
        final_count[slot] = sum;
    } else if (kind == 0) {  // SUM
        int64_t sum = 0;
        for (int buf = 0; buf < num_buffers; buf++) {
            sum += multi_sum[buf * buf_stride + slot];
        }
        final_sum[slot] = sum;
    } else if (kind == 2) {  // AVG: 同时累加 count 与 sum
        int64_t cnt = 0, sm = 0;
        for (int buf = 0; buf < num_buffers; buf++) {
            cnt += multi_count[buf * buf_stride + slot];
            sm  += multi_sum[buf * buf_stride + slot];
        }
        final_count[slot] = cnt;
        final_sum[slot] = sm;
    } else if (kind == 3) {  // MIN
        int64_t mn = INT64_MAX;
        for (int buf = 0; buf < num_buffers; buf++) {
            int64_t v = multi_min[buf * buf_stride + slot];
            mn = min(mn, v);
        }
        final_min[slot] = mn;
    } else if (kind == 4) {  // MAX
        int64_t mx = INT64_MIN;
        for (int buf = 0; buf < num_buffers; buf++) {
            int64_t v = multi_max[buf * buf_stride + slot];
            mx = max(mx, v);
        }
        final_max[slot] = mx;
    }

    // present: 只让 a==0 的 thread 写（避免多 atomic OR）
    // 每个 key_slot 由 num_aggs 个 thread 共享，a==0 的那个负责写 present_final
    if (a == 0) {
        int present_val = 0;
        for (int buf = 0; buf < num_buffers; buf++) {
            present_val |= present_multi[buf * value_range + key_slot];
        }
        present_final[key_slot] = present_val;
    }
}

}  // namespace lightningdb
