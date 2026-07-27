# TPC-H Benchmark 结果报告

> 阶段：M10 — TPC-H 集成 benchmark
> 日期：2026-07-27
> 硬件：NVIDIA RTX 5060 Ti 16GB（Blackwell, SM 12.0）+ AMD Ryzen CPU
> 编译选项：`USE_GPU=ON`、`USE_V2_SHARED_MEM=ON`、MSVC `/O2`、CUDA `-O3`
> 数据规模：sf=0.5（customer 50K / orders 500K / lineitem 2M）

---

## 1. 测试方法

### 1.1 数据集

由于 TPC-H dbgen 在 Windows 编译麻烦，使用**自研合成数据生成器**（`tools/tpch_data.h`）。
数据不严格符合 TPC-H 规范，但表结构和查询语义对齐。

| 表 | 行数 | 列数 | 说明 |
|----|------|------|------|
| region | 5 | 2 | 固定数据 |
| nation | 25 | 3 | 固定数据 |
| customer | 50,000 | 3 | c_custkey, c_name, c_nationkey |
| orders | 500,000 | 4 | o_orderkey, o_custkey, o_totalprice, o_orderdate |
| lineitem | 2,000,000 | 6 | l_orderkey, l_linenumber, l_quantity, l_extendedprice, l_returnflag, l_linestatus |

**简化点**（受当前执行引擎限制）：
- `l_returnflag` / `l_linestatus` 用 INT64（0/1）替代 STRING（AggOperator 只支持 INT64 GROUP BY）
- `o_totalprice` / `l_quantity` 等用 INT64 替代 DOUBLE（AggOperator 的 SUM/AVG 只支持 INT64 参数）
- 日期用 INT64 epoch days 近似

### 1.2 测试流程

- 每个 query 跑 1 次 warmup + 3 次正式测量，取最小值
- CPU 路径：`Executor::set_force_cpu(true)` 强制走 CPU 算子
- GPU 路径：`Executor::set_force_gpu(true)` 强制走 GPU 算子
- 数据在内存中生成一次，两个路径共享同一份 Catalog

---

## 2. 查询定义

### Q1 — 纯聚合（SCAN + AGG）

```sql
SELECT l_linestatus, SUM(l_quantity), COUNT(*)
FROM lineitem
GROUP BY l_linestatus
```

- **算子组合**：Scan → Aggregate
- **数据规模**：2M 行 → 2 个分组
- **测试目标**：GPU 两阶段聚合（shared memory 局部 + global 合并）vs CPU hash aggregation

### Q3 — JOIN + 聚合（SCAN + JOIN + AGG）

```sql
SELECT c_nationkey, SUM(o_totalprice), COUNT(*)
FROM customer JOIN orders ON c_custkey = o_custkey
GROUP BY c_nationkey
```

- **算子组合**：Scan → Join → Aggregate
- **数据规模**：50K × 500K join → 25 个分组
- **测试目标**：GPU hash join + GPU aggregation 的组合性能

### Q5 — 大规模 JOIN（SCAN + JOIN）

```sql
SELECT * FROM orders JOIN lineitem ON o_orderkey = l_orderkey
```

- **算子组合**：Scan → Join
- **数据规模**：500K × 2M join → 2M 输出行
- **测试目标**：GPU hash join 在大规模数据上的 throughput

### Q8 — JOIN + 重过滤（SCAN + JOIN + FILTER）

```sql
SELECT * FROM customer JOIN orders ON c_custkey = o_custkey
WHERE o_totalprice > 9000
```

- **算子组合**：Scan → Join → Filter
- **数据规模**：50K × 500K join → 50K 通过过滤（~10% 选择性）
- **测试目标**：GPU hash join + GPU filter 的组合性能

### Q10 — JOIN + 轻过滤 + 投影（SCAN + JOIN + FILTER + PROJECT）

```sql
SELECT c_custkey, o_totalprice
FROM customer JOIN orders ON c_custkey = o_custkey
WHERE o_totalprice > 1000
```

- **算子组合**：Scan → Join → Filter → Project
- **数据规模**：50K × 500K join → 454K 通过过滤（~90% 选择性）
- **测试目标**：GPU hash join + GPU filter + CPU project 的组合性能

---

## 3. 结果汇总

| Query | 算子组合 | CPU (ms) | GPU (ms) | Speedup | CPU 行数 | GPU 行数 |
|-------|----------|----------|----------|---------|----------|----------|
| Q1 | SCAN + AGG | 15 | 140 | **0.11x** | 2 | 2 |
| Q3 | SCAN + JOIN + AGG | 111 | 145 | **0.77x** | 25 | 25 |
| Q5 | SCAN + JOIN (大) | 607 | 448 | **1.35x** | 2,000,000 | 2,000,000 |
| Q8 | SCAN + JOIN + FILTER | 168 | 142 | **1.18x** | 50,668 | 50,668 |
| Q10 | SCAN + JOIN + FILTER + PROJECT | 223 | 202 | **1.10x** | 454,607 | 454,607 |

> 数值 > 1.0 表示 GPU 比 CPU 快；< 1.0 表示 GPU 比 CPU 慢。
> 所有查询 CPU 与 GPU 输出行数一致，正确性验证通过。

### 3.1 关键观察

#### 观察 1：Q1 GPU 严重劣化（0.11x）

- **CPU 15ms vs GPU 140ms** — GPU 慢 9 倍
- **原因**：仅 2 个分组，GPU 两阶段聚合的 kernel launch 开销 + shared memory 初始化主导总时间
- **根因**：当前 GPU AggOperator 无论数据量大小都走两阶段流程（局部聚合 + 全局合并），缺乏小数据 fast path

#### 观察 2：Q3 GPU 略慢（0.77x）

- **CPU 111ms vs GPU 145ms** — GPU 慢 23%
- **原因**：50K × 500K join 产生 500K 行，再聚合到 25 个分组。GPU 的 join 数据传输开销 + agg kernel launch 不敌 CPU 的 cache 友好处理
- **对比 M7**：M7 中 1M×10K join GPU 比 CPU 快 11%，说明 join 规模需足够大 GPU 才有优势

#### 观察 3：Q5 GPU 首次显著领先（1.35x）

- **CPU 607ms vs GPU 448ms** — GPU 快 35%
- **原因**：500K × 2M join 产生 2M 输出行，GPU 并行 build hash table 的优势在大 build side 上充分体现
- **对比 M7**：M7 中 1M×10K GPU 快 11%，本次 500K×2M GPU 快 35%，说明数据量越大 GPU 优势越明显

#### 观察 4：Q8/Q10 GPU 小幅领先（1.10x ~ 1.18x）

- **Q8**：CPU 168ms vs GPU 142ms（1.18x）— 重过滤（10%）减少输出行数，GPU filter kernel 的并行扫描优势体现
- **Q10**：CPU 223ms vs GPU 202ms（1.10x）— 轻过滤（90%）输出行数多，project 阶段在 CPU 上做，削弱了 GPU 优势

#### 观察 5：GPU 优势随数据量增长

| 数据规模 | GPU 优势查询数 | 最佳 speedup |
|----------|---------------|-------------|
| sf=0.05（5K/50K/200K） | 1/5（Q8 1.22x） | 1.22x |
| sf=0.5（50K/500K/2M） | 3/5（Q5/Q8/Q10） | 1.35x |

**结论**：当前 GPU 实现在**大规模 JOIN**场景下有明确优势（1.35x），但在**小数据聚合**和**中小规模 JOIN+AGG**场景下不如 CPU。

---

## 4. 不支持的 TPC-H 查询

TPC-H 共 22 个查询，本次仅跑通 5 个简化版本。其余 17 个查询不支持的原因：

### 4.1 语法限制

| 限制 | 影响的查询 | 说明 |
|------|-----------|------|
| 不支持子查询 | Q2, Q13, Q15, Q16, Q17, Q20, Q22 | 当前 parser 不支持 `IN (SELECT ...)`、`EXISTS`、标量子查询 |
| 不支持 CASE WHEN | Q8（完整版）, Q13, Q22 | 当前 parser/executor 不支持条件表达式 |
| 不支持多表 GROUP BY | Q1（完整版）, Q10（完整版） | AggOperator 只支持单列 GROUP BY |
| 不支持 STRING GROUP BY | Q3（完整版）, Q10（完整版） | AggOperator 只支持 INT64 GROUP BY |
| 不支持 JOIN 多条件 | Q5（完整版）, Q8（完整版） | HashJoin 只支持单个等值条件 `left.key = right.key` |
| 不支持 DISTINCT | Q21 | 当前 parser/executor 未实现 |
| 不支持 UNION | Q22 | 当前 parser/executor 未实现 |
| 不支持窗口函数 | 无（TPC-H 无窗口函数，但完整 SQL 标准有） | — |

### 4.2 类型限制

| 限制 | 影响 | 说明 |
|------|------|------|
| SUM/AVG 只支持 INT64 | Q1 完整版 l_quantity 是 DOUBLE | AggOperator 的 `AggState.sum_i64` 只支持 int64 累加 |
| 不支持 DATE/TIMESTAMP 类型 | Q7, Q8 的日期处理 | 当前用 INT64 epoch days 近似 |
| 不支持 DECIMAL | 金融精度查询 | 当前所有数值用 INT64/FLOAT/DOUBLE |

### 4.3 优化器限制

| 限制 | 影响 | 说明 |
|------|------|------|
| 无 Filter Pushdown | Q5, Q8, Q10 | Filter 在 JOIN 之后执行，无法下推到 Scan 层 |
| 无 Join Reorder | Q5（完整版 6 表 join） | M9 只做 build/probe swap，不做多表 join 顺序优化 |
| 无 Column Pruning | Q5 SELECT * | 扫描所有列，无法只读必要列 |

---

## 5. 复现步骤

```powershell
# 编译（在 LightningDB 目录下）
cmake -B build -S . -G "Visual Studio 17 2022" -A x64 -T "version=14.44,cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0" -DUSE_GPU=ON -DUSE_V2_SHARED_MEM=ON
cmake --build build --config Release --target tpch_bench

# 运行 benchmark（sf=0.5, 3 次重复）
.\build\bin\Release\tpch_bench.exe 0.5 3

# 也可跑小数据量快速验证
.\build\bin\Release\tpch_bench.exe 0.05 1
```

---

## 6. 原始数据

原始 benchmark 输出见 `results/tpch_bench_raw.txt`。
完整运行日志见 `results/tpch_bench_run.log`。
