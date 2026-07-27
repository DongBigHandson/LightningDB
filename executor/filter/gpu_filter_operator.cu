#include "executor/filter/gpu_filter_operator.h"

#include <stdexcept>
#include <vector>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>

#include "executor/expr/expr.h"
#include "gpu/memory/gpu_buffer.cuh"
#include "gpu/memory/gpu_column.cuh"
#include "gpu/kernels/filter_kernels.cuh"
#include "storage/column/column.h"

namespace lightningdb {

namespace {

// 谓词信息：从 Expr 树解析出的 <col> <op> <literal> 三元组
struct PredicateInfo {
    int col_idx;          // 谓词列在 schema 中的索引
    CompareOp op;         // 比较运算符
    bool is_float;        // literal 是否为浮点
    int64_t int_val;      // 整型 literal 值
    double float_val;     // 浮点 literal 值
};

// 判断字符串是否为比较运算符
bool is_comparison_op(const std::string& op) {
    return op == "=" || op == "==" || op == "!=" || op == "<>" ||
           op == "<" || op == ">" || op == "<=" || op == ">=";
}

// 从 Expr 树解析谓词。
// 支持 <col> <op> <literal> 和 <literal> <op> <col> 两种形式。
PredicateInfo parse_predicate(const Expr& expr, const Schema& schema) {
    if (expr.kind != Expr::BINARY_OP) {
        throw std::runtime_error(
            "GpuFilter: predicate must be a comparison, got non-BINARY_OP expr");
    }
    if (!is_comparison_op(expr.str_val)) {
        throw std::runtime_error(
            "GpuFilter: unsupported operator: " + expr.str_val);
    }
    if (expr.children.size() != 2) {
        throw std::runtime_error("GpuFilter: BINARY_OP must have 2 children");
    }

    const Expr* col_expr = nullptr;
    const Expr* lit_expr = nullptr;
    bool swapped = false;

    // 形式 1: col <op> literal
    if (expr.children[0]->kind == Expr::COLUMN_REF &&
        (expr.children[1]->kind == Expr::LITERAL_INT ||
         expr.children[1]->kind == Expr::LITERAL_FLOAT)) {
        col_expr = expr.children[0].get();
        lit_expr = expr.children[1].get();
    }
    // 形式 2: literal <op> col
    else if (expr.children[1]->kind == Expr::COLUMN_REF &&
             (expr.children[0]->kind == Expr::LITERAL_INT ||
              expr.children[0]->kind == Expr::LITERAL_FLOAT)) {
        col_expr = expr.children[1].get();
        lit_expr = expr.children[0].get();
        swapped = true;
    } else {
        throw std::runtime_error(
            "GpuFilter: predicate must be <col> <op> <literal> or <literal> <op> <col>");
    }

    // 查找列索引
    int col_idx = find_column_in_schema(schema, col_expr->name);
    if (col_idx < 0) {
        throw std::runtime_error("GpuFilter: column not found: " + col_expr->name);
    }

    // 检查列类型（必须是数值类型）
    TypeId col_type = schema.column(col_idx).type;
    if (col_type == TypeId::STRING) {
        throw std::runtime_error(
            "GpuFilter: STRING column not supported in predicate (M5 limitation)");
    }

    // 解析运算符
    CompareOp op = parse_compare_op(expr.str_val.c_str());
    if (swapped) {
        op = swap_compare_op(op);
    }

    PredicateInfo info;
    info.col_idx = col_idx;
    info.op = op;
    info.is_float = (lit_expr->kind == Expr::LITERAL_FLOAT);
    info.int_val = lit_expr->int_val;
    info.float_val = lit_expr->float_val;
    return info;
}

// 获取比较值，转换为列的类型
template<typename T>
T get_compare_value(const PredicateInfo& info) {
    if (info.is_float) {
        return static_cast<T>(info.float_val);
    }
    return static_cast<T>(info.int_val);
}

// GPU 上紧凑化数值列：拷到 GPU → scatter_kernel → 拷回 host
template<typename T>
static std::unique_ptr<Column> compact_gpu_numeric(
    const Column* src,
    const bool* dev_mask,
    const size_t* dev_scatter,
    size_t num_rows,
    size_t output_count)
{
    // 拷到 GPU（GpuColumn::from_column 内部按类型分派读取列数据）
    GpuColumn dev_input = GpuColumn::from_column(src);

    // 分配输出 GPU 缓冲区
    GpuBuffer<T> dev_output(output_count);

    // 启动 scatter kernel
    int block_size = 256;
    size_t grid = (num_rows + block_size - 1) / block_size;
    scatter_kernel<T><<<grid, block_size>>>(
        dev_input.typed_data<T>(),
        dev_mask,
        dev_scatter,
        num_rows,
        dev_output.data());
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 拷回 host
    auto result = std::make_unique<TypedColumn<T>>();
    result->reserve(output_count);
    std::vector<T> buffer(output_count);
    dev_output.copy_to_host(buffer.data());
    for (T v : buffer) {
        result->append(v);
    }
    return result;
}

// CPU 上紧凑化 STRING 列（用 GPU 算出的 mask）
// host_mask 用 char 而非 bool，因为 std::vector<bool> 是位压缩特化，没有 data()
static std::unique_ptr<Column> compact_cpu_string(
    const Column* src,
    const std::vector<char>& host_mask,
    size_t output_count)
{
    const auto* typed = static_cast<const StringColumn*>(src);
    auto result = std::make_unique<StringColumn>();
    result->reserve(output_count);
    for (size_t i = 0; i < host_mask.size(); i++) {
        if (host_mask[i]) {
            result->append(typed->get_value(i));
        }
    }
    return result;
}

// 按 predicate 类型分派 GPU filter
// has_output: 输出参数，true 表示有行通过（返回的 Batch 非空），
//             false 表示本批无行通过，调用方应继续拉取下一批。
template<typename T>
static Batch filter_typed(Batch& input,
                          const PredicateInfo& pred,
                          const Schema& output_schema,
                          bool& has_output)
{
    has_output = false;
    size_t n = input.num_rows;
    if (n == 0) {
        return Batch();
    }

    Column* pred_col = input.columns[pred.col_idx];

    // 1. 谓词列拷到 GPU
    GpuColumn dev_pred = GpuColumn::from_column(pred_col);

    // 2. 分配 mask 缓冲区
    GpuBuffer<bool> dev_mask(n);

    // 3. 启动 filter_mask_kernel
    T compare_val = get_compare_value<T>(pred);
    int block_size = 256;
    size_t grid = (n + block_size - 1) / block_size;
    filter_mask_kernel<T><<<grid, block_size>>>(
        dev_pred.typed_data<T>(), n, compare_val, pred.op, dev_mask.data());
    cudaDeviceSynchronize();
    LIGHTNINGDB_CHECK_CUDA_ERROR();

    // 4. thrust::exclusive_scan 计算 scatter 索引
    GpuBuffer<size_t> dev_scatter(n);
    thrust::device_ptr<bool> mask_ptr(dev_mask.data());
    thrust::device_ptr<size_t> scatter_ptr(dev_scatter.data());
    thrust::exclusive_scan(thrust::device,
                           mask_ptr, mask_ptr + n,
                           scatter_ptr, size_t(0));

    // 5. 计算输出行数 = 最后一个 scatter 索引 + (最后一个 mask ? 1 : 0)
    size_t output_count = 0;
    if (n > 0) {
        bool last_mask;
        size_t last_scatter;
        cudaMemcpy(&last_mask, dev_mask.data() + n - 1, sizeof(bool),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
        cudaMemcpy(&last_scatter, dev_scatter.data() + n - 1, sizeof(size_t),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
        output_count = last_scatter + (last_mask ? 1 : 0);
    }

    if (output_count == 0) {
        return Batch();  // 本批无行通过，has_output 保持 false
    }
    has_output = true;

    // 6. 紧凑化所有列
    std::vector<Column*> out_cols;
    std::vector<std::unique_ptr<Column>> owned;
    out_cols.reserve(input.columns.size());
    owned.reserve(input.columns.size());

    // 预取 mask 到 host（STRING 列需要）
    // 用 char 而非 bool，因为 std::vector<bool> 是位压缩特化，没有 data()
    std::vector<char> host_mask;
    bool has_string = false;
    for (Column* src : input.columns) {
        if (src->type() == TypeId::STRING) {
            has_string = true;
            break;
        }
    }
    if (has_string) {
        host_mask.resize(n);
        cudaMemcpy(host_mask.data(), dev_mask.data(), n * sizeof(bool),
                   cudaMemcpyDeviceToHost);
        LIGHTNINGDB_CHECK_CUDA_ERROR();
    }

    for (Column* src : input.columns) {
        switch (src->type()) {
            case TypeId::INT32: {
                auto col = compact_gpu_numeric<int32_t>(
                    src, dev_mask.data(), dev_scatter.data(), n, output_count);
                out_cols.push_back(col.get());
                owned.push_back(std::move(col));
                break;
            }
            case TypeId::INT64: {
                auto col = compact_gpu_numeric<int64_t>(
                    src, dev_mask.data(), dev_scatter.data(), n, output_count);
                out_cols.push_back(col.get());
                owned.push_back(std::move(col));
                break;
            }
            case TypeId::FLOAT: {
                auto col = compact_gpu_numeric<float>(
                    src, dev_mask.data(), dev_scatter.data(), n, output_count);
                out_cols.push_back(col.get());
                owned.push_back(std::move(col));
                break;
            }
            case TypeId::DOUBLE: {
                auto col = compact_gpu_numeric<double>(
                    src, dev_mask.data(), dev_scatter.data(), n, output_count);
                out_cols.push_back(col.get());
                owned.push_back(std::move(col));
                break;
            }
            case TypeId::STRING: {
                auto col = compact_cpu_string(src, host_mask, output_count);
                out_cols.push_back(col.get());
                owned.push_back(std::move(col));
                break;
            }
        }
    }

    Batch out;
    out.num_rows = output_count;
    out.columns = std::move(out_cols);
    out.schema = output_schema;
    out.owned = std::move(owned);
    return out;
}

}  // namespace

GpuFilterOperator::GpuFilterOperator(std::unique_ptr<Operator> child,
                                     std::unique_ptr<Expr> predicate,
                                     Schema output_schema)
    : child_(std::move(child)),
      predicate_(std::move(predicate)),
      output_schema_(std::move(output_schema)) {}

Batch GpuFilterOperator::next() {
    while (true) {
        Batch input = child_->next();
        if (input.empty()) {
            return Batch();  // child 结束
        }

        // 解析谓词
        PredicateInfo pred = parse_predicate(*predicate_, input.schema);

        // 按谓词列类型分派
        TypeId pred_type = input.schema.column(pred.col_idx).type;
        bool has_output = false;
        Batch result;
        switch (pred_type) {
            case TypeId::INT32:
                result = filter_typed<int32_t>(input, pred, output_schema_, has_output);
                break;
            case TypeId::INT64:
                result = filter_typed<int64_t>(input, pred, output_schema_, has_output);
                break;
            case TypeId::FLOAT:
                result = filter_typed<float>(input, pred, output_schema_, has_output);
                break;
            case TypeId::DOUBLE:
                result = filter_typed<double>(input, pred, output_schema_, has_output);
                break;
            case TypeId::STRING:
                throw std::runtime_error(
                    "GpuFilter: STRING column in predicate not supported (M5)");
            default:
                throw std::runtime_error("GpuFilter: unknown predicate column type");
        }
        if (has_output) {
            return result;  // 本批有行通过
        }
        // 本批无行通过，继续拉取下一批（与 CPU FilterOperator 行为一致）
    }
}

void GpuFilterOperator::reset() {
    child_->reset();
}

}  // namespace lightningdb
