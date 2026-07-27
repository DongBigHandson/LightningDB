#include "executor/pipeline/pipeline.h"

#include <stdexcept>

#include "executor/agg/agg_operator.h"
#include "executor/expr/expr.h"
#include "executor/filter/filter_operator.h"
#include "executor/join/hash_join_operator.h"
#include "executor/project/project_operator.h"
#include "executor/scan/scan_operator.h"
#include "sql/parser/sql_parser.h"
#include "storage/table/schema.h"

#ifdef LIGHTNINGDB_USE_GPU
#include "executor/agg/gpu_agg_operator.cuh"
#include "executor/join/gpu_hash_join_v1.h"
#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
#include "executor/join/gpu_hash_join_v2.h"
#endif
#endif

namespace lightningdb {

Pipeline::Pipeline(std::unique_ptr<Operator> root) : root_(std::move(root)) {}

std::vector<Batch> Pipeline::execute() {
    std::vector<Batch> results;
    while (true) {
        Batch b = root_->next();
        if (b.empty()) break;
        results.push_back(std::move(b));
    }
    return results;
}

Batch Pipeline::next() { return root_->next(); }

void Pipeline::reset() { root_->reset(); }

Executor::Executor(Catalog* catalog) : catalog_(catalog) {}

std::vector<Batch> Executor::execute(const LogicalPlanNode& plan) {
    auto root = build_operator(plan);
    Pipeline pipeline(std::move(root));
    return pipeline.execute();
}

std::vector<Batch> Executor::execute_sql(const std::string& sql) {
    SQLParser parser;
    auto plan = parser.parse(sql);
    return execute(*plan);
}

std::unique_ptr<Operator> Executor::build_operator(const LogicalPlanNode& plan) {
    switch (plan.op_type) {
        case LogicalOpType::SCAN: {
            Table* table = catalog_->get_table(plan.table_name);
            if (!table) {
                throw std::runtime_error("table not found: " + plan.table_name);
            }
            return std::make_unique<ScanOperator>(table, table->schema());
        }
        case LogicalOpType::FILTER: {
            // Filter 的输出 schema 与 child 相同
            auto child = build_operator(*plan.children[0]);
            Schema child_schema = child->output_schema();
            return std::make_unique<FilterOperator>(
                std::move(child), plan.predicate->clone(), std::move(child_schema));
        }
        case LogicalOpType::PROJECT: {
            auto child = build_operator(*plan.children[0]);
            Schema child_schema = child->output_schema();
            // 根据投影表达式推断输出 schema
            std::vector<ColumnDef> out_cols;
            out_cols.reserve(plan.projections.size());
            for (const auto& proj : plan.projections) {
                TypeId t = ExprEvaluator::infer_type(*proj, child_schema);
                out_cols.push_back({expr_to_name(*proj), t});
            }
            Schema out_schema(std::move(out_cols));
            // 深拷贝投影表达式
            std::vector<std::unique_ptr<Expr>> projs;
            projs.reserve(plan.projections.size());
            for (const auto& proj : plan.projections) {
                projs.push_back(proj->clone());
            }
            return std::make_unique<ProjectOperator>(
                std::move(child), std::move(projs), std::move(out_schema));
        }
        case LogicalOpType::AGGREGATE: {
            // M8: Aggregation 算子（GROUP BY + SUM/COUNT/AVG/MIN/MAX）
            auto child = build_operator(*plan.children[0]);
            Schema child_schema = child->output_schema();

            // 解析 group_by 表达式（M8 只支持单列 COLUMN_REF）
            std::vector<std::unique_ptr<Expr>> group_by_exprs;
            for (const auto& g : plan.group_by) {
                group_by_exprs.push_back(g->clone());
            }

            // 解析 aggregates：每个 FUNC_CALL → AggFunc + arg Expr
            std::vector<AggFunc> agg_funcs;
            std::vector<std::unique_ptr<Expr>> agg_args;
            agg_funcs.reserve(plan.aggregates.size());
            agg_args.reserve(plan.aggregates.size());
            for (const auto& agg_expr : plan.aggregates) {
                if (agg_expr->kind != Expr::FUNC_CALL) {
                    throw std::runtime_error(
                        "AGGREGATE: expected FUNC_CALL but got non-function expr");
                }
                AggFunc func = parse_agg_func(agg_expr->name);

                // COUNT(*) 或 COUNT(col)：M8 一律按 COUNT(*) 处理
                // 其他聚合函数需要恰好 1 个参数（COLUMN_REF）
                if (func == AggFunc::COUNT) {
                    // COUNT(*) 或 COUNT(col) → 不读参数列
                    agg_funcs.push_back(func);
                    agg_args.push_back(nullptr);  // 占位
                } else {
                    if (agg_expr->children.size() != 1) {
                        throw std::runtime_error(
                            "AGGREGATE: " + agg_expr->name +
                            " expects exactly 1 argument");
                    }
                    agg_funcs.push_back(func);
                    agg_args.push_back(agg_expr->children[0]->clone());
                }
            }

            // 构建输出 schema：[group_by cols] + [agg result cols]
            std::vector<ColumnDef> out_cols;
            for (const auto& g : group_by_exprs) {
                int idx = find_column_in_schema(child_schema, g->name);
                if (idx < 0) {
                    throw std::runtime_error(
                        "AGGREGATE: group by column not found: " + g->name);
                }
                out_cols.push_back({strip_table_prefix(g->name),
                                    child_schema.column(idx).type});
            }
            for (size_t a = 0; a < agg_funcs.size(); a++) {
                std::string agg_name = std::string(agg_func_name(agg_funcs[a]));
                // 列名：COUNT(*) / SUM(col) / AVG(col) / MIN(col) / MAX(col)
                std::string arg_str;
                if (agg_funcs[a] == AggFunc::COUNT) {
                    arg_str = "*";
                } else {
                    arg_str = strip_table_prefix(agg_args[a]->name);
                }
                std::string col_name = agg_name + "(" + arg_str + ")";
                TypeId result_type = (agg_funcs[a] == AggFunc::AVG)
                                         ? TypeId::DOUBLE
                                         : TypeId::INT64;
                out_cols.push_back({col_name, result_type});
            }
            Schema out_schema(std::move(out_cols));

#ifdef LIGHTNINGDB_USE_GPU
            return std::make_unique<GpuAggOperator>(
                std::move(child), std::move(group_by_exprs),
                std::move(agg_funcs), std::move(agg_args),
                std::move(out_schema));
#else
            return std::make_unique<AggOperator>(
                std::move(child), std::move(group_by_exprs),
                std::move(agg_funcs), std::move(agg_args),
                std::move(out_schema));
#endif
        }
        case LogicalOpType::JOIN: {
            // M6/M7: 构建 HashJoinOperator
            // left = 探测侧（SQL 左表），right = 构建侧（SQL 右表）
            auto left = build_operator(*plan.children[0]);
            auto right = build_operator(*plan.children[1]);
            Schema left_schema = left->output_schema();
            Schema right_schema = right->output_schema();

            // 解析 join 条件：M6 只支持 "left.key = right.key" 简单等值连接
            // join_cond 是 BINARY_OP "="，children[0] 是左表列，children[1] 是右表列
            if (!plan.join_cond ||
                plan.join_cond->kind != Expr::BINARY_OP ||
                plan.join_cond->str_val != "=" ||
                plan.join_cond->children.size() != 2 ||
                plan.join_cond->children[0]->kind != Expr::COLUMN_REF ||
                plan.join_cond->children[1]->kind != Expr::COLUMN_REF) {
                throw std::runtime_error(
                    "HashJoin: M6 only supports simple equality join (left.key = right.key)");
            }
            std::string left_key = strip_table_prefix(plan.join_cond->children[0]->name);
            std::string right_key = strip_table_prefix(plan.join_cond->children[1]->name);

            // 构建输出 schema：左表列 + 右表列
            // 列名冲突时右表列加 "_right" 后缀（如两表都有 customer_id）
            std::vector<ColumnDef> out_cols;
            out_cols.reserve(left_schema.column_count() + right_schema.column_count());
            for (const auto& col : left_schema.columns()) {
                out_cols.push_back(col);
            }
            for (const auto& col : right_schema.columns()) {
                std::string name = col.name;
                if (left_schema.find_column(name) >= 0) {
                    name = name + "_right";
                }
                out_cols.push_back({name, col.type});
            }
            Schema out_schema(std::move(out_cols));

#ifdef LIGHTNINGDB_USE_GPU
            // M7: GPU Hash Join
#ifdef LIGHTNINGDB_USE_V2_SHARED_MEM
            return std::make_unique<GpuHashJoinV2>(
                std::move(left), std::move(right),
                std::move(left_key), std::move(right_key),
                plan.join_type, std::move(out_schema));
#else
            return std::make_unique<GpuHashJoinV1>(
                std::move(left), std::move(right),
                std::move(left_key), std::move(right_key),
                plan.join_type, std::move(out_schema));
#endif
#else
            // M6: CPU Hash Join
            return std::make_unique<HashJoinOperator>(
                std::move(left), std::move(right),
                std::move(left_key), std::move(right_key),
                plan.join_type, std::move(out_schema));
#endif
        }
        case LogicalOpType::SORT:
            throw std::runtime_error("not supported in M4: ORDER BY");
        case LogicalOpType::LIMIT:
            throw std::runtime_error("not supported in M4: LIMIT");
    }
    throw std::runtime_error("unknown logical op type");
}

}  // namespace lightningdb
