#include "executor/pipeline/pipeline.h"

#include <stdexcept>

#include "executor/expr/expr.h"
#include "executor/filter/filter_operator.h"
#include "executor/project/project_operator.h"
#include "executor/scan/scan_operator.h"
#include "sql/parser/sql_parser.h"
#include "storage/table/schema.h"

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
        case LogicalOpType::AGGREGATE:
            throw std::runtime_error("not supported in M4: GROUP BY / aggregate");
        case LogicalOpType::JOIN:
            throw std::runtime_error("not supported in M4: JOIN");
        case LogicalOpType::SORT:
            throw std::runtime_error("not supported in M4: ORDER BY");
        case LogicalOpType::LIMIT:
            throw std::runtime_error("not supported in M4: LIMIT");
    }
    throw std::runtime_error("unknown logical op type");
}

}  // namespace lightningdb
