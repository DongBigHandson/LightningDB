#include <gtest/gtest.h>
#include "storage/table/table.h"
#include "storage/table/schema.h"
#include "storage/chunk/chunk.h"

namespace lightningdb {

// 测试 Schema 基本功能
TEST(SchemaTest, Basic) {
    Schema schema({{"id", TypeId::INT64}, {"name", TypeId::STRING}, {"age", TypeId::INT32}});
    EXPECT_EQ(schema.column_count(), 3u);
    EXPECT_EQ(schema.column(0).name, "id");
    EXPECT_EQ(schema.column(0).type, TypeId::INT64);
    EXPECT_EQ(schema.column(2).name, "age");

    EXPECT_EQ(schema.find_column("name"), 1);
    EXPECT_EQ(schema.find_column("notexist"), -1);
}

// 测试 Chunk：插入少量数据并验证
TEST(ChunkTest, BasicAppend) {
    Schema schema({{"a", TypeId::INT64}, {"b", TypeId::STRING}});
    Chunk chunk(schema);

    EXPECT_EQ(chunk.row_count(), 0u);
    EXPECT_FALSE(chunk.is_full());
    EXPECT_EQ(chunk.column_count(), 2u);

    chunk.append_int64(0, 100);
    chunk.append_string(1, "hello");
    chunk.append_int64(0, 200);
    chunk.append_string(1, "world");

    EXPECT_EQ(chunk.row_count(), 2u);

    auto* col0 = chunk.column(0);
    EXPECT_EQ(col0->type(), TypeId::INT64);
    EXPECT_EQ(col0->size(), 2u);
    auto* c0 = static_cast<Int64Column*>(col0);
    EXPECT_EQ(c0->get(0), 100);
    EXPECT_EQ(c0->get(1), 200);

    auto* col1 = chunk.column(1);
    EXPECT_EQ(col1->size(), 2u);
    auto* c1 = static_cast<StringColumn*>(col1);
    EXPECT_EQ(c1->get_value(0), "hello");
    EXPECT_EQ(c1->get_value(1), "world");
}

// 测试 Chunk 满了之后 is_full
TEST(ChunkTest, IsFull) {
    Schema schema({{"x", TypeId::INT32}});
    Chunk chunk(schema);
    for (size_t i = 0; i < Chunk::kMaxRows; i++) {
        chunk.append_int32(0, static_cast<int32_t>(i));
    }
    EXPECT_TRUE(chunk.is_full());
    EXPECT_EQ(chunk.row_count(), Chunk::kMaxRows);
}

// 测试 Table：基本插入和读取
TEST(TableTest, BasicInsertRead) {
    Schema schema({{"id", TypeId::INT64}, {"name", TypeId::STRING}});
    Table table("t", schema);

    EXPECT_EQ(table.name(), "t");
    EXPECT_EQ(table.chunk_count(), 1u);  // 初始就有一个 chunk
    EXPECT_EQ(table.row_count(), 0u);

    for (int i = 0; i < 100; i++) {
        Chunk* c = table.current_chunk();
        c->append_int64(0, i);
        c->append_string(1, "v" + std::to_string(i));
    }
    EXPECT_EQ(table.row_count(), 100u);

    // 按列读出
    auto id_col = table.get_column(0);
    EXPECT_EQ(id_col->size(), 100u);
    auto* id_typed = static_cast<Int64Column*>(id_col.get());
    for (int i = 0; i < 100; i++) {
        EXPECT_EQ(id_typed->get(i), static_cast<int64_t>(i));
    }

    auto name_col = table.get_column(1);
    EXPECT_EQ(name_col->size(), 100u);
    auto* name_typed = static_cast<StringColumn*>(name_col.get());
    for (int i = 0; i < 100; i++) {
        EXPECT_EQ(name_typed->get_value(i), "v" + std::to_string(i));
    }
}

// 测试 Table：跨多个 Chunk
TEST(TableTest, MultipleChunks) {
    Schema schema({{"x", TypeId::INT64}});
    Table table("t", schema);

    // 插入超过 1 个 chunk 的数据（65536 * 2 = 131072 行）
    const int N = static_cast<int>(Chunk::kMaxRows) * 2 + 100;
    for (int i = 0; i < N; i++) {
        Chunk* c = table.current_chunk();
        c->append_int64(0, i);
    }

    EXPECT_EQ(table.row_count(), static_cast<size_t>(N));
    EXPECT_GE(table.chunk_count(), 3u);  // 至少 3 个 chunk

    // 验证数据正确性
    auto col = table.get_column(0);
    EXPECT_EQ(col->size(), static_cast<size_t>(N));
    auto* typed = static_cast<Int64Column*>(col.get());
    EXPECT_EQ(typed->get(0), 0);
    EXPECT_EQ(typed->get(N - 1), static_cast<int64_t>(N - 1));
}

}  // namespace lightningdb
