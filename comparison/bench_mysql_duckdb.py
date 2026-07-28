#!/usr/bin/env python3
"""
LightningDB 对比测试：MySQL + DuckDB benchmark
=============================================
生成与 LightningDB 完全一致的数据（同 LCG 种子），导入 MySQL 和 DuckDB，
跑 3 个聚合场景 × N 次取中位数，输出 JSON。

用法：
  python bench_mysql_duckdb.py --rows 100000
  python bench_mysql_duckdb.py --rows 1000000 --reps 5
  python bench_mysql_duckdb.py --rows 10000000 --skip-mysql  # 只跑 DuckDB

环境要求：
  - MySQL 在 127.0.0.1:3306，root/123456（已验证）
  - Python 包：pymysql, duckdb
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

# ============================================================
# 数据生成（与 LightningDB tpch_data.h 完全相同的 LCG 算法）
# ============================================================
LCG_MUL = 6364136223846793005
LCG_ADD = 1442695040888963407
LCG_MASK = (1 << 64) - 1


def lcg_next(state: int) -> int:
    state = (state * LCG_MUL + LCG_ADD) & LCG_MASK
    return state


def lcg_rand(state: int, rng: int) -> tuple:
    """返回 (新状态, [0, rng) 的随机数)。用高 32 位避免低位周期短。"""
    state = lcg_next(state)
    return state, (state >> 32) % rng


def generate_csv(filepath: str, num_rows: int, chunk_size: int = 100000):
    """生成 orders CSV：order_id, customer_id, amount
    与 LightningDB C++ benchmark 使用相同的种子和算法。"""
    state = 12345  # 与 make_orders_table 相同的种子
    total = 0
    with open(filepath, 'w', newline='', buffering=1 << 20) as f:
        writer = csv.writer(f)
        writer.writerow(['order_id', 'customer_id', 'amount'])
        for i in range(1, num_rows + 1):
            state, cust = lcg_rand(state, 10000)       # customer_id: 0-9999
            state, amt = lcg_rand(state, 9901)          # amount: 0-9900
            amount = 100 + amt                           # amount: 100-10000
            writer.writerow([i, cust, amount])
            total += 1
            if total % chunk_size == 0:
                print(f"\r  generated {total:,}/{num_rows:,} rows", end='', flush=True)
        print(f"\r  generated {total:,}/{num_rows:,} rows (done)")


# ============================================================
# MySQL benchmark
# ============================================================
MYSQL_CONFIG = {
    'host': '127.0.0.1',
    'port': 3306,
    'user': 'root',
    'password': '123456',
}

MYSQL_CREATE_DB = "CREATE DATABASE IF NOT EXISTS lightningdb_cmp"
MYSQL_USE_DB = "USE lightningdb_cmp"
MYSQL_DROP_TABLE = "DROP TABLE IF EXISTS orders"
MYSQL_CREATE_TABLE = """
    CREATE TABLE orders (
        order_id BIGINT,
        customer_id BIGINT,
        amount BIGINT
    ) ENGINE=InnoDB
"""

# 3 个测试场景（与 LightningDB 完全一致的 SQL）
QUERIES = [
    {
        'name': 'Q1_scalar_agg',
        'desc': 'SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) FROM orders',
        'sql_mysql': 'SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) FROM orders',
        'sql_duckdb': 'SELECT SUM(amount), COUNT(*), AVG(amount), MIN(amount), MAX(amount) FROM orders',
    },
    {
        'name': 'Q2_group_by',
        'desc': 'SELECT customer_id, SUM(amount), COUNT(*) FROM orders GROUP BY customer_id',
        'sql_mysql': 'SELECT customer_id, SUM(amount), COUNT(*) FROM orders GROUP BY customer_id',
        'sql_duckdb': 'SELECT customer_id, SUM(amount), COUNT(*) FROM orders GROUP BY customer_id',
    },
    {
        'name': 'Q3_filter_agg',
        'desc': 'SELECT customer_id, SUM(amount) FROM orders WHERE amount > 5000 GROUP BY customer_id',
        'sql_mysql': 'SELECT customer_id, SUM(amount) FROM orders WHERE amount > 5000 GROUP BY customer_id',
        'sql_duckdb': 'SELECT customer_id, SUM(amount) FROM orders WHERE amount > 5000 GROUP BY customer_id',
    },
]


def bench_mysql(csv_path: str, reps: int) -> list:
    """在 MySQL 上跑 3 个查询，每个跑 reps 次取中位数。返回结果列表。"""
    import pymysql
    print("\n[MySQL] Connecting...")
    conn = pymysql.connect(**MYSQL_CONFIG)
    cur = conn.cursor()

    print("[MySQL] Creating database and table...")
    cur.execute(MYSQL_CREATE_DB)
    cur.execute(MYSQL_USE_DB)
    cur.execute(MYSQL_DROP_TABLE)
    cur.execute(MYSQL_CREATE_TABLE)

    # 清空 OS 缓冲（MySQL 侧）
    conn.commit()

    # 导入数据
    print(f"[MySQL] Loading data from {csv_path}...")
    t0 = time.perf_counter()
    # MySQL LOAD DATA LOCAL INFILE 需要特殊配置，改用批量 INSERT
    local_infile = os.path.abspath(csv_path).replace('\\', '/')
    try:
        # 尝试 LOAD DATA INFILE（需要文件在 MySQL 服务器的 secure_file_priv 目录或关闭检查）
        cur.execute(f"LOAD DATA INFILE '{local_infile}' INTO TABLE orders FIELDS TERMINATED BY ',' LINES TERMINATED BY '\\n' IGNORE 1 LINES")
        conn.commit()
    except Exception as e:
        print(f"  LOAD DATA INFILE failed ({e}), falling back to batch INSERT...")
        # 回退：批量 INSERT
        cur.execute(MYSQL_DROP_TABLE)
        cur.execute(MYSQL_CREATE_TABLE)
        conn.commit()
        batch = []
        batch_size = 5000
        with open(csv_path, 'r') as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                batch.append((int(row[0]), int(row[1]), int(row[2])))
                if len(batch) >= batch_size:
                    cur.executemany("INSERT INTO orders VALUES (%s, %s, %s)", batch)
                    conn.commit()
                    batch.clear()
            if batch:
                cur.executemany("INSERT INTO orders VALUES (%s, %s, %s)", batch)
                conn.commit()
    t1 = time.perf_counter()
    load_sec = t1 - t0

    cur.execute("SELECT COUNT(*) FROM orders")
    count = cur.fetchone()[0]
    print(f"[MySQL] Loaded {count:,} rows in {load_sec:.1f}s")

    # 跑查询
    results = []
    for q in QUERIES:
        print(f"[MySQL] {q['name']}: {q['desc']}")
        # warmup 1 次
        cur.execute(q['sql_mysql'])
        cur.fetchall()

        times = []
        for r in range(reps):
            t0 = time.perf_counter()
            cur.execute(q['sql_mysql'])
            rows = cur.fetchall()
            t1 = time.perf_counter()
            ms = (t1 - t0) * 1000
            times.append(ms)
            print(f"  run {r+1}: {ms:.1f} ms ({len(rows)} rows)")

        median_ms = statistics.median(times)
        results.append({
            'name': q['name'],
            'desc': q['desc'],
            'times_ms': [round(t, 2) for t in times],
            'median_ms': round(median_ms, 2),
            'rows': len(rows),
        })
        print(f"  median: {median_ms:.1f} ms\n")

    conn.close()
    return results


# ============================================================
# DuckDB benchmark
# ============================================================
def bench_duckdb(csv_path: str, reps: int) -> list:
    """在 DuckDB 上跑 3 个查询，每个跑 reps 次取中位数。返回结果列表。"""
    import duckdb
    print("\n[DuckDB] Creating in-memory database...")
    conn = duckdb.connect(':memory:')

    print(f"[DuckDB] Loading data from {csv_path}...")
    t0 = time.perf_counter()
    conn.execute(f"""
        CREATE TABLE orders AS
        SELECT
            CAST(order_id AS BIGINT) AS order_id,
            CAST(customer_id AS BIGINT) AS customer_id,
            CAST(amount AS BIGINT) AS amount
        FROM read_csv_auto('{csv_path}')
    """)
    t1 = time.perf_counter()
    load_sec = t1 - t0

    count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    print(f"[DuckDB] Loaded {count:,} rows in {load_sec:.1f}s")

    results = []
    for q in QUERIES:
        print(f"[DuckDB] {q['name']}: {q['desc']}")
        # warmup
        conn.execute(q['sql_duckdb']).fetchall()

        times = []
        for r in range(reps):
            t0 = time.perf_counter()
            res = conn.execute(q['sql_duckdb'])
            rows = res.fetchall()
            t1 = time.perf_counter()
            ms = (t1 - t0) * 1000
            times.append(ms)
            print(f"  run {r+1}: {ms:.1f} ms ({len(rows)} rows)")

        median_ms = statistics.median(times)
        results.append({
            'name': q['name'],
            'desc': q['desc'],
            'times_ms': [round(t, 2) for t in times],
            'median_ms': round(median_ms, 2),
            'rows': len(rows),
        })
        print(f"  median: {median_ms:.1f} ms\n")

    conn.close()
    return results


# ============================================================
# main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='MySQL + DuckDB benchmark for LightningDB comparison')
    parser.add_argument('--rows', type=int, default=100000, help='Number of rows to generate')
    parser.add_argument('--reps', type=int, default=5, help='Repetitions per query (take median)')
    parser.add_argument('--data-dir', default='data', help='Directory for CSV data files')
    parser.add_argument('--results-dir', default='results', help='Directory for JSON results')
    parser.add_argument('--skip-mysql', action='store_true', help='Skip MySQL benchmark')
    parser.add_argument('--skip-duckdb', action='store_true', help='Skip DuckDB benchmark')
    parser.add_argument('--regen-data', action='store_true', help='Force regenerate CSV even if exists')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / f"orders_{args.rows}.csv"

    # 1. 生成数据
    if not csv_path.exists() or args.regen_data:
        print(f"=== Generating {args.rows:,} rows CSV ===")
        generate_csv(str(csv_path), args.rows)
    else:
        print(f"=== Using existing CSV: {csv_path} ===")

    csv_size_mb = csv_path.stat().st_size / (1024 * 1024)
    print(f"CSV size: {csv_size_mb:.1f} MB")

    all_results = {
        'rows': args.rows,
        'reps': args.reps,
        'csv_size_mb': round(csv_size_mb, 1),
        'mysql': [],
        'duckdb': [],
    }

    # 2. MySQL benchmark
    if not args.skip_mysql:
        try:
            all_results['mysql'] = bench_mysql(str(csv_path).replace('\\', '/'), args.reps)
        except Exception as e:
            print(f"[MySQL] FAILED: {e}")
            all_results['mysql_error'] = str(e)

    # 3. DuckDB benchmark
    if not args.skip_duckdb:
        try:
            all_results['duckdb'] = bench_duckdb(str(csv_path).replace('\\', '/'), args.reps)
        except Exception as e:
            print(f"[DuckDB] FAILED: {e}")
            all_results['duckdb_error'] = str(e)

    # 4. 输出 JSON
    out_file = results_dir / f"result_{args.rows}.json"
    with open(out_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n=== Results saved to {out_file} ===")

    # 5. 打印汇总
    print(f"\n{'='*70}")
    print(f"Summary ({args.rows:,} rows, {args.reps} reps, median ms)")
    print(f"{'='*70}")
    print(f"{'Query':<20} {'MySQL(ms)':>12} {'DuckDB(ms)':>12}")
    print(f"{'-'*20} {'-'*12} {'-'*12}")
    for i, q in enumerate(QUERIES):
        mysql_ms = all_results['mysql'][i]['median_ms'] if i < len(all_results['mysql']) else '-'
        duckdb_ms = all_results['duckdb'][i]['median_ms'] if i < len(all_results['duckdb']) else '-'
        print(f"{q['name']:<20} {str(mysql_ms):>12} {str(duckdb_ms):>12}")


if __name__ == '__main__':
    main()
