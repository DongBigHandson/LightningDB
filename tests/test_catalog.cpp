#include <gtest/gtest.h>
#include "storage/catalog/catalog.h"
#include "storage/table/table.h"

namespace lightningdb {

TEST(CatalogTest, AddAndGetTable) {
    Catalog catalog;
    EXPECT_EQ(catalog.table_count(), 0u);

    auto table = std::make_unique<Table>("customer",
        Schema({{"id", TypeId::INT64}, {"name", TypeId::STRING}}));
    catalog.add_table(std::move(table));

    EXPECT_EQ(catalog.table_count(), 1u);
    EXPECT_TRUE(catalog.has_table("customer"));

    Table* t = catalog.get_table("customer");
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->name(), "customer");
    EXPECT_EQ(t->schema().column_count(), 2u);
}

TEST(CatalogTest, GetNonExistentTable) {
    Catalog catalog;
    EXPECT_FALSE(catalog.has_table("nope"));
    EXPECT_EQ(catalog.get_table("nope"), nullptr);
}

TEST(CatalogTest, DropTable) {
    Catalog catalog;
    catalog.add_table(std::make_unique<Table>("t1", Schema()));
    catalog.add_table(std::make_unique<Table>("t2", Schema()));
    EXPECT_EQ(catalog.table_count(), 2u);

    EXPECT_TRUE(catalog.drop_table("t1"));
    EXPECT_EQ(catalog.table_count(), 1u);
    EXPECT_FALSE(catalog.has_table("t1"));
    EXPECT_TRUE(catalog.has_table("t2"));

    // 删除不存在的表返回 false
    EXPECT_FALSE(catalog.drop_table("nope"));
}

TEST(CatalogTest, MultipleTables) {
    Catalog catalog;
    catalog.add_table(std::make_unique<Table>("users",
        Schema({{"uid", TypeId::INT64}})));
    catalog.add_table(std::make_unique<Table>("orders",
        Schema({{"oid", TypeId::INT64}, {"uid", TypeId::INT64}})));

    EXPECT_EQ(catalog.table_count(), 2u);
    EXPECT_TRUE(catalog.has_table("users"));
    EXPECT_TRUE(catalog.has_table("orders"));

    Table* orders = catalog.get_table("orders");
    ASSERT_NE(orders, nullptr);
    EXPECT_EQ(orders->schema().column_count(), 2u);
    EXPECT_EQ(orders->schema().find_column("uid"), 1);
}

}  // namespace lightningdb
