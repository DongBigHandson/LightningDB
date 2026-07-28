# LightningDB

A GPU-accelerated columnar OLAP database built from scratch in C++17 + CUDA. Portfolio project.

Implements a self-contained SQL parser, columnar storage, a CPU/GPU dual-path execution engine, and a cost-based optimizer. **Hot-mode GPU queries beat DuckDB on Q1/Q2/Q3 at 10M rows**, and the CPU path outperforms MySQL by 6-50x on OLAP aggregations. 88 unit tests, TPC-H benchmark included.

## 技术栈

- **C++17 + CUDA 13.0**，无外部运行时依赖（不依赖 cuDF/RMM）
- **MSVC 19.44**（VS 2022 BuildTools），CMake ≥ 3.20
- **GPU**: NVIDIA RTX 5060 Ti 16GB（Blackwell, SM 12.0, 4608 CUDA cores）
- **测试**: Google Test 1.14 + Google Benchmark 1.8（FetchContent 集成）

## 功能特性

| 模块 | 实现 |
|------|------|
| SQL Parser | 自研递归下降 parser（~580 行 C++），支持 SELECT/WHERE/JOIN/GROUP BY/ORDER BY/LIMIT，6 级表达式优先级 |
| 列式存储 | Column/Chunk/Table/Catalog 四层架构，StringColumn 字典编码，Chunk 固定 65536 行 |
| 执行引擎 | Volcano 拉模型 + 向量化（批 65536 行），Scan/Filter/Project/HashJoin/Aggregation 五大算子 |
| GPU 算子 | 自写 CUDA kernel：Scan/Filter（thrust compaction）、Hash Join（V1 基础 + V2 共享内存优化）、两阶段 Aggregation |
| 优化器 | Cost-based，行数估算 + CPU/GPU 路径自动切换（< 10万行 → CPU，≥ 10万行 → GPU）+ JOIN build side swap |

## 架构

```
SQL 文本
  │
  ▼
┌───────────────┐    递归下降 tokenizer + 语法分析
│  SQL Parser   │    （sql/parser/sql_parser.cpp）
└───────┬───────┘
        │ LogicalPlan
        ▼
┌───────────────┐    行数估算 + CPU/GPU 路径选择 + JOIN swap
│  Optimizer    │    （sql/optimizer/cost_model.cpp）
└───────┬───────┘
        │ PhysicalPlan
        ▼
┌───────────────────────────────────────────────┐
│  Volcano 执行引擎（executor/pipeline/）       │
│  ┌─────┐  ┌───────┐  ┌──────┐  ┌─────┐  ┌───┐ │
│  │Scan │→│Filter │→│Join  │→│Agg  │→│Prj│ │
│  └─────┘  └───────┘  └──────┘  └─────┘  └───┘ │
│     每个算子有 CPU 版 + GPU 版（USE_GPU=ON）   │
└─────────────────────┬─────────────────────────┘
                      │
                      ▼
┌───────────────┐    Column/Chunk/Table/Catalog
│  列式存储      │    （storage/）
│  字典编码      │
└───────────────┘
```

## Performance Highlights

Full benchmark scripts and raw JSON results are in [comparison/](comparison/). Headline numbers on 10M-row single-table OLAP queries (median of 5 runs + 1 warmup):

### LightningDB GPU (hot, data resident) vs DuckDB

| Query | LightningDB GPU hot | DuckDB | Speedup |
|-------|---------------------|--------|---------|
| Q1 scalar agg (SUM/COUNT/AVG/MIN/MAX) | **1.74 ms** | 3.7 ms | **2.13x** |
| Q2 GROUP BY (10K groups) | **14.83 ms** | 46.6 ms | **3.14x** |
| Q3 Filter + GROUP BY | **9.76 ms** | 33.3 ms | **3.41x** |

### LightningDB CPU vs MySQL (no index)

| Query (1M rows) | LightningDB CPU | MySQL | Speedup |
|-----------------|-----------------|-------|---------|
| Q1 scalar agg | 20 ms | 813 ms | **40.7x** |
| Q2 GROUP BY | 30 ms | 1516 ms | **50.5x** |
| Q3 Filter + GROUP BY | 104 ms | 1053 ms | **10.1x** |

### GPU optimization journey (10M rows, Q3 Filter+GROUP BY)

648 ms (baseline) → 137 ms (perfect hash + fused kernel) → 131 ms (mem pool + multi-stream) → 26 ms (chunk pipeline) → **9.76 ms hot** (data residency). **66x total speedup.**

Charts: [vs MySQL/DuckDB](comparison/results/vs_mysql_chart.png) · [GPU speedup](comparison/results/gpu_speedup_chart.png) · [latency](comparison/results/latency_chart.png). Full report: [comparison/report.md](comparison/report.md).

## Quick Start

### Build

```powershell
# Clone
git clone https://github.com/DongBigHandson/LightningDB.git
cd LightningDB

# Configure (Windows + MSVC + CUDA)
# Adjust the CUDA path to match your installation.
cmake -B build -S . -G "Visual Studio 17 2022" -A x64 ^
  -T "version=14.44,cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0" ^
  -DUSE_GPU=ON -DUSE_V2_SHARED_MEM=ON

# Build
cmake --build build --config Release
```

> Without `-DUSE_GPU=ON`, only CPU operators are compiled (default), so the project can be built and tested on machines without an NVIDIA GPU.

### Run tests

```powershell
ctest --test-dir build --build-config Release --output-on-failure
```

Or run an individual test suite:

```powershell
.\build\bin\Release\lightningdb_storage_test.exe
.\build\bin\Release\lightningdb_sql_test.exe
.\build\bin\Release\lightningdb_executor_test.exe
.\build\bin\Release\lightningdb_join_test.exe
.\build\bin\Release\lightningdb_agg_test.exe
.\build\bin\Release\lightningdb_optimizer_test.exe
.\build\bin\Release\lightningdb_gpu_test.exe       # requires USE_GPU=ON
.\build\bin\Release\lightningdb_gpu_join_test.exe  # requires USE_GPU=ON
```

### Run TPC-H benchmark

```powershell
# sf=0.5 dataset (customer 50K / orders 500K / lineitem 2M), 3 repetitions
.\build\bin\Release\tpch_bench.exe 0.5 3

# Quick smoke test with a tiny dataset
.\build\bin\Release\tpch_bench.exe 0.05 1
```

Data is produced by a built-in synthetic generator (`tools/tpch_data.h`); no TPC-H dbgen required. See [results/tpch_results.md](results/tpch_results.md).

### Run single-operator benchmarks

```powershell
.\build\bin\Release\gpu_filter_bench.exe   # 1M/10M/100M row Filter
.\build\bin\Release\gpu_join_bench.exe     # GPU Hash Join V1 vs V2
```

### 交互式 SQL 控制台 (CLI)

启动后预加载 100 万行 `orders` 示例数据，可直接输入 SQL 交互查询：

```powershell
.\build\bin\Release\lightningdb_cli.exe
```

```
====================================
  LightningDB Interactive SQL Console
====================================
Type 'help' for help, 'exit' to quit.

Generating sample data (1,000,000 rows for table orders)...done
Warming up GPU runtime...done (75.12 ms)

lightningdb> tables
Tables: (catalog has no list API; known table: orders)
  orders (1000000 rows)

lightningdb> SELECT COUNT(*) FROM orders;
COUNT(*)
--------------------------------------------------------------------------------
1000000
1 row(s) in total
Elapsed: 2.63 ms [GPU]

lightningdb> gpu
[GPU forced]
lightningdb> SELECT customer_id, SUM(amount) FROM orders GROUP BY customer_id;
customer_id | SUM(amount)
--------------------------------------------------------------------------------
0 | 504950
1 | 504900
...
50 rows total
Elapsed: 78.77 ms [GPU]

lightningdb> residency on
[GPU data residency enabled]
lightningdb> SELECT customer_id, SUM(amount) FROM orders GROUP BY customer_id;
... (residency hit, no H2D)
Elapsed: 14.83 ms [GPU]

lightningdb> CREATE TABLE t (a INT, b INT);
OK (0.12 ms)
lightningdb> INSERT INTO t VALUES (1, 10), (2, 20), (3, 30);
OK (0.03 ms)
lightningdb> SELECT SUM(a) FROM t;
SUM(a)
--------------------------------------------------------------------------------
6
1 row(s) in total
Elapsed: 0.05 ms [CPU]

lightningdb> exit
Bye!
```

**CLI 内置命令**（不需要分号）：

| 命令 | 作用 |
|------|------|
| `help` | 显示帮助 |
| `tables` | 列出已知表 |
| `schema <table>` | 查看表结构 |
| `gpu` / `cpu` / `auto` | 强制 GPU / CPU / 自动选择 |
| `residency on` / `residency off` | 开启 / 关闭 GPU 显存驻留 |
| `clear` | 清空当前输入缓冲区 |
| `exit` / `quit` | 退出 |

**支持的 SQL**：`CREATE TABLE` / `INSERT INTO ... VALUES` / `SELECT ... FROM ... [WHERE ...] [GROUP BY ...] [JOIN ...] [ORDER BY ...]`，类型支持 `INT` / `BIGINT` / `FLOAT` / `DOUBLE` / `VARCHAR`。SQL 可跨行输入，以 `;` 结尾执行。

**启动期 GPU 预热**：CLI 启动时主动触发 CUDA context、`GpuStreamManager`、`GpuMemoryPool` 的初始化并预分配 1MB 显存块，让内存池有缓存块可复用。这样首次 GPU 查询无需承担 50-70ms 的初始化开销（例如 `SELECT COUNT(*) FROM orders` 首次从 71ms 降到 2.6ms）。

## Benchmark 结果摘要

### Single operator

| 算子 | 数据规模 | CPU | GPU | Speedup |
|------|----------|-----|-----|---------|
| Filter | 1M 行 | 123ms | 41ms | **3.0x** |
| Filter | 100M 行 | 12,300ms | 4,100ms | **3.0x** |
| Aggregation | 1M 行 (1000 groups) | ~300ms | 25ms | **~12x** |
| Hash Join V2 | 1M×10K | 44.4ms | 40.0ms | **1.11x** |

### TPC-H queries (sf=0.5)

| 查询 | 算子组合 | CPU | GPU | Speedup |
|------|----------|-----|-----|---------|
| Q5 | 大规模 JOIN（500K×2M） | 607ms | 448ms | **1.35x** |
| Q8 | JOIN + FILTER | 168ms | 142ms | **1.18x** |
| Q10 | JOIN + FILTER + PROJECT | 223ms | 202ms | **1.10x** |
| Q1 | 小分组聚合（2 groups） | 15ms | 140ms | 0.11x |
| Q3 | JOIN + AGG（中小规模） | 111ms | 145ms | 0.77x |

**核心结论**：GPU 在大数据 Filter / Aggregation / 大规模 JOIN 场景有明确优势；小数据量时 kernel launch + PCIe 传输开销主导，cost model 自动切换 CPU 路径。详见 [docs/performance-analysis.md](docs/performance-analysis.md)。

## 目录结构

```
LightningDB/
├── sql/                # 自研 SQL parser + 优化器
│   ├── parser/         # 递归下降 parser（tokenizer + 语法分析）
│   ├── plan/           # LogicalPlan / PhysicalPlan
│   └── optimizer/      # Cost-based 优化器（M9）
├── storage/            # 列式存储（Column/Chunk/Table/Catalog）
├── executor/           # Volcano 执行引擎
│   ├── scan/ filter/ join/ agg/ project/   # 算子（CPU + GPU）
│   └── pipeline/       # Pipeline 调度 + Executor 入口
├── gpu/                # CUDA kernel + GpuBuffer/GpuColumn
│   ├── memory/         # cudaMemPool + GpuBufferPool（数据驻留）+ PinnedHostBuffer
│   ├── stream/         # 多流双缓冲 stream manager
│   └── kernels/        # filter / agg / reduce / radix partition kernels
├── cli/                # 交互式 SQL 控制台（lightningdb_cli）
├── tools/              # TPC-H 数据生成 + 加载
├── bench/              # Google Benchmark 用例
├── comparison/         # vs MySQL / DuckDB 对比测试脚本 + 结果 + 报告
├── tests/              # 88 个单元测试
├── docs/               # 设计文档 + 性能分析
└── results/            # benchmark 原始输出 + 报告
```

## 设计文档

- [M7 GPU Hash Join 优化对比](docs/join-optimization.md) — V1 基础版 vs V2 共享内存优化
- [M10 性能分析报告](docs/performance-analysis.md) — 各算子瓶颈分析 + 优化方向
- [TPC-H Benchmark 结果](results/tpch_results.md) — 5 个简化查询 CPU vs GPU 对比
- [技术博客草稿](docs/blog-draft.md) — "从零实现 GPU 加速数据库的 6 个月"
- [对比测试报告](comparison/report.md) — vs MySQL / DuckDB 完整测试报告 + 优化历程

## 里程碑

| 里程碑 | 内容 | 状态 |
|--------|------|------|
| M1 | 项目骨架 + CMake | ✅ |
| M2 | 列式存储（Column/Chunk/Table/Catalog） | ✅ |
| M3 | 自研 SQL parser（递归下降） | ✅ |
| M4 | CPU 执行引擎 + Scan/Filter/Project | ✅ |
| M5 | GPU Scan + Filter（自写 CUDA kernel） | ✅ |
| M6 | CPU Hash Join | ✅ |
| M7 | GPU Hash Join（V1 + V2 共享内存优化） | ✅ |
| M8 | Aggregation（CPU + GPU 两阶段） | ✅ |
| M9 | Cost-based 查询优化器 | ✅ |
| M10 | TPC-H benchmark + 性能分析 + 求职素材 | ✅ |

## License

Apache License 2.0
