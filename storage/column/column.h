#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <type_traits>

namespace lightningdb {

// 列支持的数据类型枚举
enum class TypeId : uint8_t {
    INT32,
    INT64,
    FLOAT,
    DOUBLE,
    STRING
};

// 返回类型的可读名称
inline const char* type_name(TypeId t) {
    switch (t) {
        case TypeId::INT32:  return "INT32";
        case TypeId::INT64:  return "INT64";
        case TypeId::FLOAT:  return "FLOAT";
        case TypeId::DOUBLE: return "DOUBLE";
        case TypeId::STRING: return "STRING";
    }
    return "UNKNOWN";
}

// 返回定长类型的字节大小；STRING 变长返回 0
inline size_t type_size(TypeId t) {
    switch (t) {
        case TypeId::INT32:  return sizeof(int32_t);
        case TypeId::INT64:  return sizeof(int64_t);
        case TypeId::FLOAT:  return sizeof(float);
        case TypeId::DOUBLE: return sizeof(double);
        case TypeId::STRING: return 0;
    }
    return 0;
}

// 列的抽象基类。非模板，持有类型信息，提供统一接口。
class Column {
public:
    virtual ~Column() = default;
    virtual TypeId type() const = 0;
    virtual size_t size() const = 0;
    virtual size_t memory_usage() const = 0;
    virtual std::unique_ptr<Column> clone() const = 0;
};

// 数值类型的模板列：INT32/INT64/FLOAT/DOUBLE，plain encoding。
// 模板实现必须放在头文件中。
template <typename T>
class TypedColumn : public Column {
    static_assert(std::is_same_v<T, int32_t> ||
                  std::is_same_v<T, int64_t> ||
                  std::is_same_v<T, float> ||
                  std::is_same_v<T, double>,
                  "TypedColumn only supports int32_t/int64_t/float/double");

public:
    TypedColumn() = default;
    explicit TypedColumn(std::vector<T> data) : data_(std::move(data)) {}

    TypeId type() const override;
    size_t size() const override { return data_.size(); }
    size_t memory_usage() const override { return data_.size() * sizeof(T); }
    std::unique_ptr<Column> clone() const override {
        return std::make_unique<TypedColumn<T>>(data_);
    }

    void append(T value) { data_.push_back(value); }
    void reserve(size_t n) { data_.reserve(n); }

    const T* data() const { return data_.data(); }
    T* mutable_data() { return data_.data(); }
    T get(size_t i) const { return data_[i]; }
    const std::vector<T>& vector() const { return data_; }

private:
    std::vector<T> data_;
};

// TypedColumn::type() 的模板特化：必须 inline 放在头文件中
template <> inline TypeId TypedColumn<int32_t>::type() const { return TypeId::INT32; }
template <> inline TypeId TypedColumn<int64_t>::type() const { return TypeId::INT64; }
template <> inline TypeId TypedColumn<float>::type()  const { return TypeId::FLOAT; }
template <> inline TypeId TypedColumn<double>::type() const { return TypeId::DOUBLE; }

// 字符串列：字典编码。
// 存 dictionary_ (去重字符串) + codes_ (每行一个 int32_t 索引)。
// 查找用 unordered_map 保证 O(1)，避免 100 万行测试时 O(n^2) 退化。
class StringColumn : public Column {
public:
    StringColumn() = default;

    TypeId type() const override { return TypeId::STRING; }
    size_t size() const override { return codes_.size(); }
    size_t memory_usage() const override;
    std::unique_ptr<Column> clone() const override;

    // 追加一个字符串，返回它在字典中的 code。若字符串是新值则加入字典。
    void append(const std::string& value);
    void reserve(size_t n) { codes_.reserve(n); }

    int32_t get_code(size_t i) const { return codes_[i]; }
    std::string get_value(size_t i) const { return dictionary_[codes_[i]]; }
    const std::vector<int32_t>& codes() const { return codes_; }
    const std::vector<std::string>& dictionary() const { return dictionary_; }

private:
    std::vector<std::string> dictionary_;
    std::vector<int32_t> codes_;
    std::unordered_map<std::string, int32_t> dict_lookup_;  // 字符串 -> code
};

// 类型别名
using Int32Column  = TypedColumn<int32_t>;
using Int64Column  = TypedColumn<int64_t>;
using FloatColumn  = TypedColumn<float>;
using DoubleColumn = TypedColumn<double>;

// 工厂函数：按 TypeId 创建空列
std::unique_ptr<Column> make_column(TypeId t);

}  // namespace lightningdb
