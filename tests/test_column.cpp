#include <gtest/gtest.h>
#include "storage/column/column.h"

namespace lightningdb {

// 测试 Int64Column：append 100 个值，验证 size/get/data
TEST(ColumnTest, Int64ColumnBasic) {
    Int64Column col;
    EXPECT_EQ(col.size(), 0u);
    EXPECT_EQ(col.type(), TypeId::INT64);

    for (int i = 0; i < 100; i++) {
        col.append(static_cast<int64_t>(i * 7));
    }
    EXPECT_EQ(col.size(), 100u);

    for (int i = 0; i < 100; i++) {
        EXPECT_EQ(col.get(i), static_cast<int64_t>(i * 7));
    }

    const int64_t* p = col.data();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[99], 99 * 7);

    // memory_usage = 100 * 8
    EXPECT_EQ(col.memory_usage(), 100u * sizeof(int64_t));
}

// 测试 Int32Column
TEST(ColumnTest, Int32ColumnBasic) {
    Int32Column col;
    col.append(10);
    col.append(20);
    col.append(30);
    EXPECT_EQ(col.size(), 3u);
    EXPECT_EQ(col.type(), TypeId::INT32);
    EXPECT_EQ(col.get(0), 10);
    EXPECT_EQ(col.get(1), 20);
    EXPECT_EQ(col.get(2), 30);
    EXPECT_EQ(col.memory_usage(), 3u * sizeof(int32_t));
}

// 测试 FloatColumn / DoubleColumn
TEST(ColumnTest, FloatDoubleColumnBasic) {
    FloatColumn fc;
    fc.append(1.5f);
    fc.append(2.5f);
    EXPECT_EQ(fc.type(), TypeId::FLOAT);
    EXPECT_FLOAT_EQ(fc.get(0), 1.5f);
    EXPECT_FLOAT_EQ(fc.get(1), 2.5f);

    DoubleColumn dc;
    dc.append(3.14);
    dc.append(2.71);
    EXPECT_EQ(dc.type(), TypeId::DOUBLE);
    EXPECT_DOUBLE_EQ(dc.get(0), 3.14);
    EXPECT_DOUBLE_EQ(dc.get(1), 2.71);
}

// 测试 StringColumn 字典编码：append "a"/"b"/"a"/"c"
// 期望 dictionary size=3, codes=[0,1,0,2]
TEST(ColumnTest, StringColumnDictionaryEncoding) {
    StringColumn col;
    col.append("a");
    col.append("b");
    col.append("a");
    col.append("c");

    EXPECT_EQ(col.type(), TypeId::STRING);
    EXPECT_EQ(col.size(), 4u);

    // 字典去重后应为 3 个："a","b","c"
    EXPECT_EQ(col.dictionary().size(), 3u);

    // codes 应为 [0,1,0,2]（按插入顺序分配 code）
    const auto& codes = col.codes();
    EXPECT_EQ(codes.size(), 4u);
    EXPECT_EQ(codes[0], 0);
    EXPECT_EQ(codes[1], 1);
    EXPECT_EQ(codes[2], 0);
    EXPECT_EQ(codes[3], 2);

    // get_value 返回原始字符串
    EXPECT_EQ(col.get_value(0), "a");
    EXPECT_EQ(col.get_value(1), "b");
    EXPECT_EQ(col.get_value(2), "a");
    EXPECT_EQ(col.get_value(3), "c");
}

// 测试 StringColumn memory_usage
TEST(ColumnTest, StringColumnMemoryUsage) {
    StringColumn col;
    col.append("hello");  // 5+1 = 6
    col.append("world");  // 5+1 = 6
    col.append("hello");  // 复用，不计字典
    col.append("xy");     // 2+1 = 3

    // codes: 4 * 4 = 16
    // dict: "hello"(6) + "world"(6) + "xy"(3) = 15
    // total = 31
    EXPECT_EQ(col.memory_usage(), 16u + 15u);
}

// 测试 clone
TEST(ColumnTest, CloneTypedColumn) {
    Int64Column original;
    for (int i = 0; i < 50; i++) {
        original.append(static_cast<int64_t>(i));
    }
    auto cloned = original.clone();
    EXPECT_EQ(cloned->type(), TypeId::INT64);
    EXPECT_EQ(cloned->size(), 50u);

    auto* typed = static_cast<Int64Column*>(cloned.get());
    for (int i = 0; i < 50; i++) {
        EXPECT_EQ(typed->get(i), static_cast<int64_t>(i));
    }

    // 修改克隆不影响原对象
    typed->append(999);
    EXPECT_EQ(cloned->size(), 51u);
    EXPECT_EQ(original.size(), 50u);
}

TEST(ColumnTest, CloneStringColumn) {
    StringColumn original;
    original.append("a");
    original.append("b");
    original.append("a");

    auto cloned = original.clone();
    EXPECT_EQ(cloned->type(), TypeId::STRING);
    EXPECT_EQ(cloned->size(), 3u);

    auto* typed = static_cast<StringColumn*>(cloned.get());
    EXPECT_EQ(typed->dictionary().size(), 2u);
    EXPECT_EQ(typed->get_value(0), "a");
    EXPECT_EQ(typed->get_value(1), "b");
    EXPECT_EQ(typed->get_value(2), "a");
}

// 测试工厂函数 make_column
TEST(ColumnTest, MakeColumn) {
    auto c1 = make_column(TypeId::INT32);
    EXPECT_EQ(c1->type(), TypeId::INT32);
    EXPECT_EQ(c1->size(), 0u);

    auto c2 = make_column(TypeId::INT64);
    EXPECT_EQ(c2->type(), TypeId::INT64);

    auto c3 = make_column(TypeId::FLOAT);
    EXPECT_EQ(c3->type(), TypeId::FLOAT);

    auto c4 = make_column(TypeId::DOUBLE);
    EXPECT_EQ(c4->type(), TypeId::DOUBLE);

    auto c5 = make_column(TypeId::STRING);
    EXPECT_EQ(c5->type(), TypeId::STRING);
}

// 测试 type_name / type_size 辅助函数
TEST(ColumnTest, TypeNameAndSize) {
    EXPECT_STREQ(type_name(TypeId::INT32), "INT32");
    EXPECT_STREQ(type_name(TypeId::STRING), "STRING");

    EXPECT_EQ(type_size(TypeId::INT32), 4u);
    EXPECT_EQ(type_size(TypeId::INT64), 8u);
    EXPECT_EQ(type_size(TypeId::FLOAT), 4u);
    EXPECT_EQ(type_size(TypeId::DOUBLE), 8u);
    EXPECT_EQ(type_size(TypeId::STRING), 0u);
}

}  // namespace lightningdb
