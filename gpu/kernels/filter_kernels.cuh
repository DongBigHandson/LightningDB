#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace lightningdb {

// 比较运算符枚举（device 友好，避免在 kernel 中用字符串比较）
enum class CompareOp : int {
    EQ = 0,  // =
    NE = 1,  // != / <>
    LT = 2,  // <
    GT = 3,  // >
    LE = 4,  // <=
    GE = 5   // >=
};

// Filter mask kernel：对输入列的每个元素计算谓词结果，写入 mask。
// 模板化以支持 int32/int64/float/double。
//
// 参数：
//   input         - 输入列数据（device）
//   num_rows      - 行数
//   compare_value - 比较值
//   op            - 比较运算符
//   mask          - 输出 mask 数组（device，bool 类型）
template<typename T>
__global__ void filter_mask_kernel(
    const T* input,
    size_t num_rows,
    T compare_value,
    CompareOp op,
    bool* mask)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_rows) return;

    T val = input[i];
    bool pass = false;
    switch (op) {
        case CompareOp::EQ: pass = (val == compare_value); break;
        case CompareOp::NE: pass = (val != compare_value); break;
        case CompareOp::LT: pass = (val <  compare_value); break;
        case CompareOp::GT: pass = (val >  compare_value); break;
        case CompareOp::LE: pass = (val <= compare_value); break;
        case CompareOp::GE: pass = (val >= compare_value); break;
    }
    mask[i] = pass;
}

// Scatter kernel：根据 mask 和 scatter 索引（exclusive scan 结果），
// 把通过过滤的元素紧凑地写入 output。
//
// 参数：
//   input          - 输入列数据（device）
//   mask           - 过滤 mask（device）
//   scatter_indices - exclusive scan 结果（device），mask[i]=true 时 output[scatter_indices[i]]=input[i]
//   num_rows       - 行数
//   output         - 输出缓冲区（device，已按 output_count 分配）
template<typename T>
__global__ void scatter_kernel(
    const T* input,
    const bool* mask,
    const size_t* scatter_indices,
    size_t num_rows,
    T* output)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_rows) return;
    if (mask[i]) {
        output[scatter_indices[i]] = input[i];
    }
}

// 辅助：根据字符串运算符返回 CompareOp 枚举
inline CompareOp parse_compare_op(const char* op_str) {
    if (op_str[0] == '=' && op_str[1] == '\0') return CompareOp::EQ;
    if (op_str[0] == '=' && op_str[1] == '=') return CompareOp::EQ;
    if (op_str[0] == '!' && op_str[1] == '=') return CompareOp::NE;
    if (op_str[0] == '<' && op_str[1] == '>') return CompareOp::NE;
    if (op_str[0] == '<' && op_str[1] == '=') return CompareOp::LE;
    if (op_str[0] == '>' && op_str[1] == '=') return CompareOp::GE;
    if (op_str[0] == '<' && op_str[1] == '\0') return CompareOp::LT;
    if (op_str[0] == '>' && op_str[1] == '\0') return CompareOp::GT;
    return CompareOp::EQ;  // fallback
}

// 辅助：交换比较运算符方向（用于 literal <op> col 形式）
inline CompareOp swap_compare_op(CompareOp op) {
    switch (op) {
        case CompareOp::EQ: return CompareOp::EQ;
        case CompareOp::NE: return CompareOp::NE;
        case CompareOp::LT: return CompareOp::GT;
        case CompareOp::GT: return CompareOp::LT;
        case CompareOp::LE: return CompareOp::GE;
        case CompareOp::GE: return CompareOp::LE;
    }
    return op;
}

// 辅助：计算 CUDA kernel launch 参数
inline void compute_launch_params(size_t num_rows, int block_size,
                                   size_t& grid_size) {
    grid_size = (num_rows + block_size - 1) / block_size;
}

}  // namespace lightningdb
