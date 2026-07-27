#include "column.h"

namespace lightningdb {

// StringColumn::append：查字典，没有就加入，然后写 code。
// unordered_map 保证 100 万行整体 O(N) 而非 O(N^2)。
void StringColumn::append(const std::string& value) {
    auto it = dict_lookup_.find(value);
    int32_t code;
    if (it == dict_lookup_.end()) {
        code = static_cast<int32_t>(dictionary_.size());
        dictionary_.push_back(value);
        dict_lookup_[value] = code;
    } else {
        code = it->second;
    }
    codes_.push_back(code);
}

// 内存占用：codes 数组 + 字典中字符串实际数据。
// 不计 std::string 对象开销和 unordered_map 开销，反映"逻辑数据大小"。
size_t StringColumn::memory_usage() const {
    size_t total = codes_.size() * sizeof(int32_t);
    for (const auto& s : dictionary_) {
        total += s.size() + 1;  // 字符串数据 + null 终止符
    }
    return total;
}

std::unique_ptr<Column> StringColumn::clone() const {
    auto col = std::make_unique<StringColumn>();
    col->dictionary_ = dictionary_;
    col->codes_ = codes_;
    col->dict_lookup_ = dict_lookup_;
    return col;
}

// 工厂函数：按 TypeId 创建对应的空列
std::unique_ptr<Column> make_column(TypeId t) {
    switch (t) {
        case TypeId::INT32:  return std::make_unique<Int32Column>();
        case TypeId::INT64:  return std::make_unique<Int64Column>();
        case TypeId::FLOAT:  return std::make_unique<FloatColumn>();
        case TypeId::DOUBLE: return std::make_unique<DoubleColumn>();
        case TypeId::STRING: return std::make_unique<StringColumn>();
    }
    throw std::invalid_argument("Unknown TypeId");
}

}  // namespace lightningdb
