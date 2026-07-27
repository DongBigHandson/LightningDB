#include <gtest/gtest.h>
#include <cuda_runtime.h>

__global__ void add_kernel(int* a, int* b, int* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

TEST(HelloCuda, Add) {
    const int N = 1024;
    int *a, *b, *c;
    cudaMallocManaged(&a, N * sizeof(int));
    cudaMallocManaged(&b, N * sizeof(int));
    cudaMallocManaged(&c, N * sizeof(int));
    for (int i = 0; i < N; i++) { a[i] = i; b[i] = i * 2; }
    add_kernel<<<(N+255)/256, 256>>>(a, b, c, N);
    cudaDeviceSynchronize();
    EXPECT_EQ(c[0], 0);
    EXPECT_EQ(c[100], 300);
    EXPECT_EQ(c[1023], 1023 * 3);
    cudaFree(a); cudaFree(b); cudaFree(c);
}
