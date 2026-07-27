#include "executor/pipeline/pipeline.h"

#include <stdexcept>

#include "executor/scan/scan_operator.h"
#include "sql/parser/sql_parser.h"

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
        // Filter / Project / Aggregate / Join / Sort / Limit 在 Task 12/13 接入
        case LogicalOpType::FILTER:
        case LogicalOpType::PROJECT:
        case LogicalOpType::AGGREGATE:
        case LogicalOpType::JOIN:
        case LogicalOpType::SORT:
        case LogicalOpType::LIMIT:
            throw std::runtime_error("not supported in M4");
    }
    throw std::runtime_error("unknown logical op type");
}

}  // namespace lightningdb
