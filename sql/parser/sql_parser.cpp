#include "sql/parser/sql_parser.h"

#include <cctype>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace lightningdb {

// ---------------- 关键字集合 ----------------
// 大小写不敏感：tokenizer 读出 word 后，转大写判断是否属于关键字
static bool is_keyword(const std::string& word) {
    static const std::unordered_set<std::string> kw = {
        "SELECT", "FROM", "WHERE", "GROUP", "BY", "JOIN", "ON",
        "ORDER", "LIMIT", "AND", "OR", "INNER", "LEFT", "RIGHT",
        "OUTER", "ASC", "DESC", "AS", "NOT",
        "CREATE", "TABLE",
        "INSERT", "INTO", "VALUES"
    };
    std::string upper;
    upper.reserve(word.size());
    for (char c : word) upper += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return kw.count(upper) > 0;
}

// 大小写不敏感比较两个字符串
static bool iequals(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (std::toupper(static_cast<unsigned char>(a[i])) !=
            std::toupper(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

// 判断运算符是否为比较运算符
static bool is_comparison_op(const std::string& op) {
    return op == "=" || op == "==" || op == "!=" || op == "<>" ||
           op == "<" || op == ">" || op == "<=" || op == ">=";
}

// ---------------- 词法分析 ----------------
std::vector<SQLParser::Token> SQLParser::tokenize(const std::string& sql) {
    std::vector<Token> tokens;
    size_t i = 0;
    const size_t n = sql.size();

    while (i < n) {
        char c = sql[i];
        size_t start = i;

        // 跳过空白字符
        if (std::isspace(static_cast<unsigned char>(c))) {
            i++;
            continue;
        }

        // 分号视为语句结束，跳过（M3 只支持单条语句）
        if (c == ';') {
            i++;
            continue;
        }

        // 标识符 / 关键字：字母或下划线开头，后接字母数字下划线
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            i++;
            while (i < n && (std::isalnum(static_cast<unsigned char>(sql[i])) || sql[i] == '_')) {
                i++;
            }
            std::string word = sql.substr(start, i - start);
            Token t;
            t.position = start;
            t.value = word;
            t.type = is_keyword(word) ? Token::KEYWORD : Token::IDENT;
            tokens.push_back(std::move(t));
            continue;
        }

        // 数字字面量：整数或浮点（含小数点）
        if (std::isdigit(static_cast<unsigned char>(c))) {
            i++;
            while (i < n && std::isdigit(static_cast<unsigned char>(sql[i]))) i++;
            if (i < n && sql[i] == '.') {
                i++;
                while (i < n && std::isdigit(static_cast<unsigned char>(sql[i]))) i++;
            }
            Token t;
            t.position = start;
            t.value = sql.substr(start, i - start);
            t.type = Token::NUMBER;
            tokens.push_back(std::move(t));
            continue;
        }

        // 字符串字面量：单引号包裹，内部 '' 表示转义的单引号
        if (c == '\'') {
            i++;  // 跳过开始引号
            std::string str;
            bool closed = false;
            while (i < n) {
                if (sql[i] == '\'') {
                    if (i + 1 < n && sql[i + 1] == '\'') {
                        // 转义的单引号
                        str += '\'';
                        i += 2;
                    } else {
                        i++;  // 跳过结束引号
                        closed = true;
                        break;
                    }
                } else {
                    str += sql[i];
                    i++;
                }
            }
            if (!closed) {
                error("Unterminated string literal", start);
            }
            Token t;
            t.position = start;
            t.value = str;
            t.type = Token::STRING;
            tokens.push_back(std::move(t));
            continue;
        }

        // 单字符运算符：+ - * / =
        if (c == '+' || c == '-' || c == '*' || c == '/' || c == '=') {
            Token t;
            t.position = start;
            t.value = std::string(1, c);
            t.type = Token::OP;
            tokens.push_back(std::move(t));
            i++;
            continue;
        }

        // 可能双字符的运算符：< <= > >= <> != !
        if (c == '<' || c == '>' || c == '!') {
            std::string op(1, c);
            i++;
            if (i < n && sql[i] == '=') {
                op += '=';
                i++;
            } else if (c == '<' && i < n && sql[i] == '>') {
                op += '>';
                i++;
            } else if (c == '!') {
                // '!' 必须后跟 '='
                error("Expected '=' after '!'", start);
            }
            Token t;
            t.position = start;
            t.value = op;
            t.type = Token::OP;
            tokens.push_back(std::move(t));
            continue;
        }

        // 标点：, ( ) .
        if (c == ',' || c == '(' || c == ')' || c == '.') {
            Token t;
            t.position = start;
            t.value = std::string(1, c);
            t.type = Token::PUNCT;
            tokens.push_back(std::move(t));
            i++;
            continue;
        }

        error(std::string("Unexpected character '") + c + "'", start);
    }

    // 末尾加 END 哨兵 token
    Token end;
    end.type = Token::END;
    end.position = n;
    end.value = "<EOF>";
    tokens.push_back(std::move(end));
    return tokens;
}

// ---------------- token 访问 ----------------
const SQLParser::Token& SQLParser::peek() const {
    // pos_ 不会超过 tokens_ 大小（consume 做了 clamp），但保险起见
    if (pos_ >= tokens_.size()) {
        return tokens_.back();  // END token
    }
    return tokens_[pos_];
}

SQLParser::Token SQLParser::consume() {
    if (pos_ >= tokens_.size()) {
        return tokens_.back();  // 返回 END，不前进
    }
    return tokens_[pos_++];
}

bool SQLParser::match_keyword(const std::string& keyword) {
    if (pos_ >= tokens_.size()) return false;
    const Token& t = tokens_[pos_];
    if (t.type != Token::KEYWORD) return false;
    if (!iequals(t.value, keyword)) return false;
    pos_++;
    return true;
}

bool SQLParser::check_punct(char c) const {
    const Token& t = peek();
    return t.type == Token::PUNCT && t.value == std::string(1, c);
}

void SQLParser::expect_punct(char c, const std::string& context) {
    const Token& t = peek();
    if (t.type != Token::PUNCT || t.value != std::string(1, c)) {
        error("Expected '" + std::string(1, c) + "' in " + context +
              " but got: '" + t.value + "'", t.position);
    }
    consume();
}

void SQLParser::expect_keyword(const std::string& keyword, const std::string& context) {
    if (!match_keyword(keyword)) {
        const Token& t = peek();
        error("Expected keyword " + keyword + " in " + context +
              " but got: '" + t.value + "'", t.position);
    }
}

std::string SQLParser::expect_ident(const std::string& context) {
    const Token& t = peek();
    if (t.type != Token::IDENT) {
        error("Expected identifier in " + context + " but got: '" + t.value + "'", t.position);
    }
    return consume().value;
}

[[noreturn]] void SQLParser::error(const std::string& msg, size_t pos) {
    throw std::runtime_error("SQL parse error at position " + std::to_string(pos) + ": " + msg);
}

// ---------------- 入口 ----------------
std::unique_ptr<LogicalPlanNode> SQLParser::parse(const std::string& sql) {
    source_ = sql;
    tokens_ = tokenize(sql);
    pos_ = 0;

    // 按首关键字分发：
    //   CREATE → parse_create_table
    //   INSERT → parse_insert
    //   其它（SELECT 等）→ parse_select
    std::unique_ptr<LogicalPlanNode> plan;
    const Token& first = peek();
    if (first.type == Token::KEYWORD && iequals(first.value, "CREATE")) {
        plan = parse_create_table();
    } else if (first.type == Token::KEYWORD && iequals(first.value, "INSERT")) {
        plan = parse_insert();
    } else {
        plan = parse_select();
    }

    // 解析完整条语句后，应当到达输入末尾（末尾分号已被 tokenizer 跳过）
    const Token& t = peek();
    if (t.type != Token::END) {
        error("Unexpected token after statement: '" + t.value + "'", t.position);
    }
    return plan;
}

// ---------------- CREATE TABLE 语句 ----------------
// 语法：
//   CREATE TABLE table_name ( col1 TYPE1, col2 TYPE2, ... )
// 支持类型：INT / BIGINT / FLOAT / DOUBLE / VARCHAR（大小写不敏感）
// 类型名未注册为关键字，按 IDENT 读取后校验。
std::unique_ptr<LogicalPlanNode> SQLParser::parse_create_table() {
    expect_keyword("CREATE", "start of create table");
    expect_keyword("TABLE", "after CREATE");

    // 表名
    std::string table_name = expect_ident("create table name");

    expect_punct('(', "create table column list");

    auto node = std::make_unique<LogicalPlanNode>(LogicalOpType::CREATE_TABLE);
    node->create_table.table_name = table_name;

    // 循环解析列定义：列名 + 类型，逗号分隔，至少一列
    while (true) {
        std::string col_name = expect_ident("column name");

        // 类型名：读一个 IDENT（INT/BIGINT/FLOAT/DOUBLE/VARCHAR 未注册为关键字）
        const Token& type_tok = peek();
        if (type_tok.type != Token::IDENT) {
            error("Expected column type but got: '" + type_tok.value + "'",
                  type_tok.position);
        }
        std::string type_name = consume().value;

        // 大小写不敏感校验类型名
        std::string type_upper;
        type_upper.reserve(type_name.size());
        for (char c : type_name) {
            type_upper += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
        if (type_upper != "INT" && type_upper != "BIGINT" &&
            type_upper != "FLOAT" && type_upper != "DOUBLE" &&
            type_upper != "VARCHAR") {
            error("Unsupported column type: '" + type_name +
                  "' (supported: INT, BIGINT, FLOAT, DOUBLE, VARCHAR)",
                  type_tok.position);
        }

        CreateTableColumnDef col_def;
        col_def.name = col_name;
        col_def.type = type_upper;  // 统一存大写，便于后续映射
        node->create_table.columns.push_back(std::move(col_def));

        // 逗号继续，右括号结束
        if (check_punct(',')) {
            consume();  // 消费 ,
            continue;
        }
        if (check_punct(')')) {
            break;
        }
        const Token& t = peek();
        error("Expected ',' or ')' in column list but got: '" + t.value + "'",
              t.position);
    }

    expect_punct(')', "end of create table column list");

    return node;
}

// ---------------- INSERT 语句 ----------------
// 语法：
//   INSERT INTO table_name VALUES (v1, v2, ...), (v3, v4, ...)
// 值类型：
//   - NUMBER 无小数点 → InsertValue::INT（int64）
//   - NUMBER 含小数点 → InsertValue::DOUBLE
//   - STRING 单引号   → InsertValue::STRING
// 暂不支持列名指定（INSERT INTO t (a,b) VALUES ...）。
std::unique_ptr<LogicalPlanNode> SQLParser::parse_insert() {
    expect_keyword("INSERT", "start of insert");
    expect_keyword("INTO", "after INSERT");

    // 表名
    std::string table_name = expect_ident("insert target table");

    expect_keyword("VALUES", "in INSERT");

    auto node = std::make_unique<LogicalPlanNode>(LogicalOpType::INSERT);
    node->insert.table_name = table_name;

    // 循环解析多行：(v1, v2, ...), (v3, v4, ...
    while (true) {
        expect_punct('(', "insert values row");

        std::vector<InsertValue> row;
        // 解析一行内的值列表，逗号分隔，至少一个值
        while (true) {
            const Token& t = peek();
            InsertValue v;

            // 支持负数字面量：'-' 后跟 NUMBER
            bool negative = false;
            if (t.type == Token::OP && t.value == "-") {
                negative = true;
                consume();  // 消费 -
                const Token& nt = peek();
                if (nt.type != Token::NUMBER) {
                    error("Expected number after '-' in VALUES but got: '" +
                              nt.value + "'",
                          nt.position);
                }
            }

            if (peek().type == Token::NUMBER) {
                Token num_tok = consume();
                if (num_tok.value.find('.') != std::string::npos) {
                    // 浮点字面量
                    v.type = InsertValue::DOUBLE;
                    try {
                        v.double_val = std::stod(num_tok.value);
                    } catch (...) {
                        error("Invalid number: '" + num_tok.value + "'",
                              num_tok.position);
                    }
                    if (negative) v.double_val = -v.double_val;
                } else {
                    // 整数字面量
                    v.type = InsertValue::INT;
                    try {
                        v.int_val = std::stoll(num_tok.value);
                    } catch (...) {
                        error("Invalid integer: '" + num_tok.value + "'",
                              num_tok.position);
                    }
                    if (negative) v.int_val = -v.int_val;
                }
            } else if (!negative && t.type == Token::STRING) {
                consume();
                v.type = InsertValue::STRING;
                v.string_val = t.value;
            } else {
                error("Expected NUMBER or STRING in VALUES but got: '" +
                          t.value + "'",
                      t.position);
            }
            row.push_back(std::move(v));

            // 逗号继续下一个值，右括号结束本行
            if (check_punct(',')) {
                consume();  // 消费 ,
                continue;
            }
            break;
        }

        expect_punct(')', "end of insert values row");
        node->insert.rows.push_back(std::move(row));

        // 逗号继续下一行，否则结束
        if (check_punct(',')) {
            consume();  // 消费 ,
            continue;
        }
        break;
    }

    return node;
}

// ---------------- SELECT 语句 ----------------
// 语法：
//   SELECT (* | expr_list) FROM table {JOIN table ON expr}
//         [WHERE expr] [GROUP BY expr_list] [ORDER BY expr_list] [LIMIT n]
std::unique_ptr<LogicalPlanNode> SQLParser::parse_select() {
    expect_keyword("SELECT", "start of query");

    // 解析 select 列表
    bool is_star = false;
    std::vector<std::unique_ptr<Expr>> projections;

    if (peek().type == Token::OP && peek().value == "*") {
        consume();  // 消费 *
        is_star = true;
    } else {
        projections = parse_expr_list();
    }

    expect_keyword("FROM", "after select list");

    // FROM 后的表名
    std::string table_name = expect_ident("from clause");

    // 构建 SCAN 叶子节点（从底向上构建计划树）
    auto current = std::make_unique<LogicalPlanNode>(LogicalOpType::SCAN);
    current->table_name = table_name;

    // 解析 JOIN（可以有多个，链式）
    while (true) {
        std::string join_type;
        if (match_keyword("INNER")) {
            expect_keyword("JOIN", "after INNER");
            join_type = "inner";
        } else if (match_keyword("LEFT")) {
            match_keyword("OUTER");  // 可选的 LEFT OUTER JOIN
            expect_keyword("JOIN", "after LEFT");
            join_type = "left";
        } else if (match_keyword("JOIN")) {
            join_type = "inner";
        } else {
            break;  // 没有更多 JOIN
        }

        std::string right_table = expect_ident("join target");
        expect_keyword("ON", "join");
        auto cond = parse_expr();

        auto join_node = std::make_unique<LogicalPlanNode>(LogicalOpType::JOIN);
        join_node->join_type = join_type;
        join_node->join_cond = std::move(cond);
        join_node->children.push_back(std::move(current));  // 左子树

        auto right_scan = std::make_unique<LogicalPlanNode>(LogicalOpType::SCAN);
        right_scan->table_name = right_table;
        join_node->children.push_back(std::move(right_scan));  // 右子树

        current = std::move(join_node);
    }

    // 解析 WHERE
    if (match_keyword("WHERE")) {
        auto pred = parse_expr();
        auto filter_node = std::make_unique<LogicalPlanNode>(LogicalOpType::FILTER);
        filter_node->predicate = std::move(pred);
        filter_node->children.push_back(std::move(current));
        current = std::move(filter_node);
    }

    // 解析 GROUP BY
    bool has_group_by = false;
    bool has_agg_func = false;
    // 检测 SELECT 列表中是否包含聚合函数（FUNC_CALL）
    for (const auto& p : projections) {
        if (p && p->kind == Expr::FUNC_CALL) {
            has_agg_func = true;
            break;
        }
    }
    if (match_keyword("GROUP")) {
        expect_keyword("BY", "after GROUP");
        auto group_by = parse_expr_list();
        has_group_by = true;

        auto agg_node = std::make_unique<LogicalPlanNode>(LogicalOpType::AGGREGATE);
        agg_node->group_by = std::move(group_by);

        // 从 projections 中收集聚合函数（FUNC_CALL）作为 aggregates
        for (auto& p : projections) {
            if (p && p->kind == Expr::FUNC_CALL) {
                agg_node->aggregates.push_back(std::move(p));
            }
        }
        agg_node->children.push_back(std::move(current));
        current = std::move(agg_node);
    } else if (has_agg_func && !is_star) {
        // M8: 标量聚合（无 GROUP BY 但 SELECT 列表含聚合函数）
        // 例如 SELECT COUNT(*), SUM(x) FROM t
        auto agg_node = std::make_unique<LogicalPlanNode>(LogicalOpType::AGGREGATE);
        // group_by 为空，表示全局单一分组
        for (auto& p : projections) {
            if (p && p->kind == Expr::FUNC_CALL) {
                agg_node->aggregates.push_back(std::move(p));
            }
        }
        agg_node->children.push_back(std::move(current));
        current = std::move(agg_node);
        has_group_by = true;  // 复用标志：避免后续创建 PROJECT 覆盖 AGGREGATE
    }

    // 解析 ORDER BY
    if (match_keyword("ORDER")) {
        expect_keyword("BY", "after ORDER");
        auto sort_keys = parse_expr_list();
        auto sort_node = std::make_unique<LogicalPlanNode>(LogicalOpType::SORT);
        sort_node->sort_keys = std::move(sort_keys);
        // 可选 ASC/DESC（M3 暂时忽略方向）
        match_keyword("ASC") || match_keyword("DESC");
        sort_node->children.push_back(std::move(current));
        current = std::move(sort_node);
    }

    // 解析 LIMIT
    if (match_keyword("LIMIT")) {
        const Token& t = peek();
        if (t.type != Token::NUMBER) {
            error("Expected number after LIMIT but got: '" + t.value + "'", t.position);
        }
        consume();
        auto limit_node = std::make_unique<LogicalPlanNode>(LogicalOpType::LIMIT);
        try {
            limit_node->limit = std::stoll(t.value);
        } catch (...) {
            error("Invalid limit value: '" + t.value + "'", t.position);
        }
        limit_node->children.push_back(std::move(current));
        current = std::move(limit_node);
    }

    // 顶层 PROJECT：SELECT * 不创建 PROJECT；GROUP BY 不创建 PROJECT（AGGREGATE 已表达输出）
    if (!is_star && !has_group_by) {
        auto proj_node = std::make_unique<LogicalPlanNode>(LogicalOpType::PROJECT);
        proj_node->projections = std::move(projections);
        proj_node->children.push_back(std::move(current));
        current = std::move(proj_node);
    }

    return current;
}

// ---------------- 表达式解析（优先级从低到高） ----------------

// parse_expr: OR 层
std::unique_ptr<Expr> SQLParser::parse_expr() {
    auto left = parse_and();
    while (match_keyword("OR")) {
        auto right = parse_and();
        auto node = std::make_unique<Expr>(Expr::BINARY_OP);
        node->str_val = "OR";
        node->children.push_back(std::move(left));
        node->children.push_back(std::move(right));
        left = std::move(node);
    }
    return left;
}

// parse_and: AND 层
std::unique_ptr<Expr> SQLParser::parse_and() {
    auto left = parse_comparison();
    while (match_keyword("AND")) {
        auto right = parse_comparison();
        auto node = std::make_unique<Expr>(Expr::BINARY_OP);
        node->str_val = "AND";
        node->children.push_back(std::move(left));
        node->children.push_back(std::move(right));
        left = std::move(node);
    }
    return left;
}

// parse_comparison: = != <> < > <= >=
std::unique_ptr<Expr> SQLParser::parse_comparison() {
    auto left = parse_additive();
    const Token& t = peek();
    if (t.type == Token::OP && is_comparison_op(t.value)) {
        std::string op = consume().value;
        // 把 == 归一化为 =
        if (op == "==") op = "=";
        auto right = parse_additive();
        auto node = std::make_unique<Expr>(Expr::BINARY_OP);
        node->str_val = op;
        node->children.push_back(std::move(left));
        node->children.push_back(std::move(right));
        return node;
    }
    return left;
}

// parse_additive: + -
std::unique_ptr<Expr> SQLParser::parse_additive() {
    auto left = parse_multiplicative();
    while (true) {
        const Token& t = peek();
        if (t.type == Token::OP && (t.value == "+" || t.value == "-")) {
            std::string op = consume().value;
            auto right = parse_multiplicative();
            auto node = std::make_unique<Expr>(Expr::BINARY_OP);
            node->str_val = op;
            node->children.push_back(std::move(left));
            node->children.push_back(std::move(right));
            left = std::move(node);
        } else {
            break;
        }
    }
    return left;
}

// parse_multiplicative: * /
std::unique_ptr<Expr> SQLParser::parse_multiplicative() {
    auto left = parse_unary();
    while (true) {
        const Token& t = peek();
        if (t.type == Token::OP && (t.value == "*" || t.value == "/")) {
            std::string op = consume().value;
            auto right = parse_unary();
            auto node = std::make_unique<Expr>(Expr::BINARY_OP);
            node->str_val = op;
            node->children.push_back(std::move(left));
            node->children.push_back(std::move(right));
            left = std::move(node);
        } else {
            break;
        }
    }
    return left;
}

// parse_unary: 一元负号（-x 转为 0 - x）
std::unique_ptr<Expr> SQLParser::parse_unary() {
    const Token& t = peek();
    if (t.type == Token::OP && t.value == "-") {
        consume();
        auto operand = parse_unary();
        auto zero = std::make_unique<Expr>(Expr::LITERAL_INT);
        zero->int_val = 0;
        auto node = std::make_unique<Expr>(Expr::BINARY_OP);
        node->str_val = "-";
        node->children.push_back(std::move(zero));
        node->children.push_back(std::move(operand));
        return node;
    }
    return parse_primary();
}

// parse_primary: 字面量 / 列引用 / 函数调用 / 括号子表达式 / 星号
std::unique_ptr<Expr> SQLParser::parse_primary() {
    const Token& t = peek();

    // 数字字面量
    if (t.type == Token::NUMBER) {
        consume();
        if (t.value.find('.') != std::string::npos) {
            auto e = std::make_unique<Expr>(Expr::LITERAL_FLOAT);
            try {
                e->float_val = std::stod(t.value);
            } catch (...) {
                error("Invalid number: '" + t.value + "'", t.position);
            }
            return e;
        }
        auto e = std::make_unique<Expr>(Expr::LITERAL_INT);
        try {
            e->int_val = std::stoll(t.value);
        } catch (...) {
            error("Invalid integer: '" + t.value + "'", t.position);
        }
        return e;
    }

    // 字符串字面量
    if (t.type == Token::STRING) {
        consume();
        auto e = std::make_unique<Expr>(Expr::LITERAL_STRING);
        e->str_val = t.value;
        return e;
    }

    // 星号（用于 COUNT(*) 等场景）
    if (t.type == Token::OP && t.value == "*") {
        consume();
        auto e = std::make_unique<Expr>(Expr::STAR);
        e->name = "*";
        return e;
    }

    // 括号子表达式
    if (t.type == Token::PUNCT && t.value == "(") {
        consume();
        auto e = parse_expr();
        expect_punct(')', "parenthesized expression");
        return e;
    }

    // 标识符：可能是列引用、表前缀列（t1.col）或函数调用
    if (t.type == Token::IDENT) {
        std::string name = consume().value;

        // 函数调用：name ( args )
        if (check_punct('(')) {
            consume();  // 消费 (
            std::vector<std::unique_ptr<Expr>> args;
            if (!check_punct(')')) {
                args = parse_expr_list();
            }
            expect_punct(')', "function call");
            auto e = std::make_unique<Expr>(Expr::FUNC_CALL);
            e->name = name;
            e->children = std::move(args);
            return e;
        }

        // 表前缀列引用：t1.col
        if (check_punct('.')) {
            consume();  // 消费 .
            std::string field = expect_ident("qualified column reference");
            auto e = std::make_unique<Expr>(Expr::COLUMN_REF);
            e->name = name + "." + field;
            return e;
        }

        // 普通列引用
        auto e = std::make_unique<Expr>(Expr::COLUMN_REF);
        e->name = name;
        return e;
    }

    error("Expected expression but got: '" + t.value + "'", t.position);
}

// 解析逗号分隔的表达式列表
std::vector<std::unique_ptr<Expr>> SQLParser::parse_expr_list() {
    std::vector<std::unique_ptr<Expr>> list;
    list.push_back(parse_expr());
    while (check_punct(',')) {
        consume();  // 消费 ,
        list.push_back(parse_expr());
    }
    return list;
}

}  // namespace lightningdb
