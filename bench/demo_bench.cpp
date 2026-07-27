#include <benchmark/benchmark.h>
#include <chrono>
#include <thread>

static void BM_DemoSleep(benchmark::State& state) {
    for (auto _ : state) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
BENCHMARK(BM_DemoSleep)->Repetitions(3);

BENCHMARK_MAIN();
