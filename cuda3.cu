#include <cuda_runtime.h>

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {

constexpr int MAX_THREADS_PER_BLOCK = 1024;

void checkCuda(cudaError_t error, const char* file, int line) {
    if (error != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(error)
                  << " at " << file << ":" << line << '\n';
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(error) checkCuda((error), __FILE__, __LINE__)

float parseFloat(const char* text, const char* name) {
    char* end = nullptr;
    errno = 0;
    const float value = std::strtof(text, &end);
    if (errno != 0 || end == text || *end != '\0' || !std::isfinite(value)) {
        std::cerr << "Invalid " << name << ": " << text << '\n';
        std::exit(EXIT_FAILURE);
    }
    return value;
}

int parseInt(const char* text, const char* name, long maximum) {
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < 1 ||
        value > maximum) {
        std::cerr << "Invalid " << name << ": " << text << '\n';
        std::exit(EXIT_FAILURE);
    }
    return static_cast<int>(value);
}

__global__ void findNeighborsTiled(const float* x, const float* y,
                                   int* neighborCount, int n, float epsilon,
                                   int minPoints) {
    __shared__ float tileX[MAX_THREADS_PER_BLOCK];
    __shared__ float tileY[MAX_THREADS_PER_BLOCK];

    int point = blockDim.x * blockIdx.x + threadIdx.x;
    bool active = point < n;
    const float epsilonSquared = epsilon * epsilon;
    int count = 0;
    float pointX = 0.0f;
    float pointY = 0.0f;
    if (active) {
        pointX = x[point];
        pointY = y[point];
    }

    for (int tileStart = 0; tileStart < n; tileStart += blockDim.x) {
        int tileIndex = tileStart + threadIdx.x;
        if (tileIndex < n) {
            tileX[threadIdx.x] = x[tileIndex];
            tileY[threadIdx.x] = y[tileIndex];
        }
        __syncthreads();

        int tileLength = n - tileStart;
        if (tileLength > blockDim.x) {
            tileLength = blockDim.x;
        }
        if (active) {
            for (int j = 0; j < tileLength; ++j) {
                const float dx = pointX - tileX[j];
                const float dy = pointY - tileY[j];
                if (dx * dx + dy * dy <= epsilonSquared) {
                    ++count;
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        neighborCount[point] = count < minPoints ? -1 : count;
    }
}

int serialNeighborResult(const std::vector<float>& x,
                         const std::vector<float>& y, int point,
                         float epsilon, int minPoints) {
    const float epsilonSquared = epsilon * epsilon;
    int count = 0;
    for (std::size_t j = 0; j < x.size(); ++j) {
        const float dx = x[point] - x[j];
        const float dy = y[point] - y[j];
        if (dx * dx + dy * dy <= epsilonSquared) {
            ++count;
        }
    }
    return count < minPoints ? -1 : count;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc > 3) {
        std::cerr << "Usage: " << argv[0]
                  << " [epsilon=0.5] [threads_per_block=256]\n";
        return EXIT_FAILURE;
    }

    int n;
    std::cout << "Enter the number of elements desired: ";
    if (!(std::cin >> n) || n < 1) {
        std::cerr << "Invalid number of elements\n";
        return EXIT_FAILURE;
    }

    int minPoints;
    std::cout << "Enter min points: ";
    if (!(std::cin >> minPoints) || minPoints < 1) {
        std::cerr << "Invalid min points\n";
        return EXIT_FAILURE;
    }

    const float epsilon = argc > 1 ? parseFloat(argv[1], "epsilon") : 0.5f;
    const int threads =
        argc > 2
            ? parseInt(argv[2], "threads_per_block", MAX_THREADS_PER_BLOCK)
            : 256;
    if (epsilon < 0.0f) {
        std::cerr << "epsilon must be non-negative\n";
        return EXIT_FAILURE;
    }

    std::vector<float> x(n);
    std::vector<float> y(n);
    std::srand(0);
    for (int i = 0; i < n; ++i) {
        x[i] = static_cast<float>(std::rand() % 1000) / 100.0f;
        y[i] = static_cast<float>(std::rand() % 1000) / 100.0f;
    }

    cudaDeviceProp properties;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    if (threads > properties.maxThreadsPerBlock) {
        std::cerr << "threads_per_block exceeds the device limit of "
                  << properties.maxThreadsPerBlock << '\n';
        return EXIT_FAILURE;
    }

    const std::size_t pointBytes = x.size() * sizeof(float);
    const std::size_t resultBytes = x.size() * sizeof(int);
    const int blocks = (n - 1) / threads + 1;
    if (blocks > properties.maxGridSize[0]) {
        std::cerr << "Dataset is too large for this block size on the device\n";
        return EXIT_FAILURE;
    }
    float* deviceX = nullptr;
    float* deviceY = nullptr;
    int* deviceResult = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&deviceX, pointBytes));
    CUDA_CHECK(cudaMalloc((void**)&deviceY, pointBytes));
    CUDA_CHECK(cudaMalloc((void**)&deviceResult, resultBytes));

    std::vector<int> result(x.size());
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float inputTransferMs = 0.0f;
    float kernelMs = 0.0f;
    float outputTransferMs = 0.0f;

    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(deviceX, x.data(), pointBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(deviceY, y.data(), pointBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&inputTransferMs, start, stop));

    CUDA_CHECK(cudaEventRecord(start));
    findNeighborsTiled<<<blocks, threads>>>(deviceX, deviceY, deviceResult, n,
                                            epsilon, minPoints);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, start, stop));

    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(result.data(), deviceResult, resultBytes,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&outputTransferMs, start, stop));

    const std::size_t checkedPoints = x.size() < 1024 ? x.size() : 1024;
    for (std::size_t sample = 0; sample < checkedPoints; ++sample) {
        const int point = checkedPoints == 1
                              ? 0
                              : static_cast<int>(
                                    sample * (x.size() - 1) / (checkedPoints - 1));
        const int expected =
            serialNeighborResult(x, y, point, epsilon, minPoints);
        if (result[point] != expected) {
            std::cerr << "CPU verification failed at point " << point
                      << ": GPU=" << result[point] << ", CPU=" << expected
                      << '\n';
            return EXIT_FAILURE;
        }
    }

    std::size_t corePoints = 0;
    for (int count : result) {
        if (count >= 0) {
            ++corePoints;
        }
    }

    std::cout << "GPU: " << properties.name << '\n'
              << "Points: " << n << ", epsilon: " << epsilon
              << ", min_points: " << minPoints << '\n'
              << "Core points: " << corePoints << ", noise points: "
              << x.size() - corePoints << '\n'
              << "CPU verification passed for " << checkedPoints << " points\n"
              << "H2D transfer time: " << inputTransferMs << " ms\n"
              << "Kernel time: " << kernelMs << " ms\n"
              << "D2H transfer time: " << outputTransferMs << " ms\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(deviceX));
    CUDA_CHECK(cudaFree(deviceY));
    CUDA_CHECK(cudaFree(deviceResult));
    return EXIT_SUCCESS;
}
