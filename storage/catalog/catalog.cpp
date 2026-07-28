#include "storage/catalog/catalog.h"

namespace lightningdb {

void Catalog::add_table(std::unique_ptr<Table> table) {
    std::string name = table->name();
    tables_[std::move(name)] = std::move(table);
}

bool Catalog::create_table(const std::string& name, const Schema& schema) {
    // 同名表已存在则不覆盖，返回 false
    if (tables_.find(name) != tables_.end()) {
        return false;
    }
    auto table = std::make_unique<Table>(name, schema);
    tables_[name] = std::move(table);
    return true;
}

Table* Catalog::get_table(const std::string& name) {
    auto it = tables_.find(name);
    if (it == tables_.end()) {
        return nullptr;
    }
    return it->second.get();
}

bool Catalog::has_table(const std::string& name) const {
    return tables_.find(name) != tables_.end();
}

bool Catalog::drop_table(const std::string& name) {
    auto it = tables_.find(name);
    if (it == tables_.end()) {
        return false;
    }
    tables_.erase(it);
    return true;
}

}  // namespace lightningdb
