#include <gtest/gtest.h>
#include <cuda_runtime.h>

namespace {

__global__ void add_kernel(const int* a, const int* b, int* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

TEST(HelloTest, CudaCompiles) {
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    ASSERT_GT(device_count, 0) << "Should have at least one CUDA device";

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name
              << ", SM " << prop.major << "." << prop.minor
              << ", " << (prop.totalGlobalMem / (1024 * 1024)) << " MB" << std::endl;

    const int n = 1024;
    int *a, *b, *c;
    cudaMallocManaged(&a, n * sizeof(int));
    cudaMallocManaged(&b, n * sizeof(int));
    cudaMallocManaged(&c, n * sizeof(int));

    for (int i = 0; i < n; i++) {
        a[i] = i;
        b[i] = i * 2;
    }

    add_kernel<<<(n + 255) / 256, 256>>>(a, b, c, n);
    cudaDeviceSynchronize();

    EXPECT_EQ(c[0], 0);
    EXPECT_EQ(c[1], 3);
    EXPECT_EQ(c[100], 300);
    EXPECT_EQ(c[1023], 1023 * 3);

    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
}

}  // namespace
