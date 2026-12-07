#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr int THREADS_PER_BLOCK = 256;
constexpr float EPSILON = 0.5f;

// =============================================
// CUDA ERROR HANDLING AND SPATIAL GRID HELPERS
// =============================================

void checkCuda(cudaError_t error, const char* file, int line) {
    if (error != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(error)
                  << " at " << file << ":" << line << '\n';
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(error) checkCuda((error), __FILE__, __LINE__)

__device__ void getCellCoordinates(float x, float y, float minX, float minY,
                                   float cellSize, int gridWidth,
                                   int gridHeight, int& cellX, int& cellY) {
    cellX = static_cast<int>(floorf((x - minX) / cellSize));
    cellY = static_cast<int>(floorf((y - minY) / cellSize));

    cellX = cellX < 0 ? 0 : (cellX >= gridWidth ? gridWidth - 1 : cellX);
    cellY = cellY < 0 ? 0 : (cellY >= gridHeight ? gridHeight - 1 : cellY);
}

// =============================================
// BUILD SPATIAL INDEX
// =============================================

__global__ void buildSpatialIndex(const float* x, const float* y,
                                  int* cellHeads, int* nextPoint, int n,
                                  float minX, float minY, float cellSize,
                                  int gridWidth, int gridHeight) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= n) {
        return;
    }

    int cellX;
    int cellY;
    getCellCoordinates(x[point], y[point], minX, minY, cellSize, gridWidth,
                       gridHeight, cellX, cellY);

    const int cell = cellY * gridWidth + cellX;
    nextPoint[point] = atomicExch(&cellHeads[cell], point);
}

// =============================================
// 1. FIND NEIGHBORS AND CORE POINTS
// =============================================

__global__ void findNeighbors(const float* x, const float* y,
                              const int* cellHeads, const int* nextPoint,
                              int* neighborCounts, int* corePoints, int n,
                              int minPoints, float epsilon, float minX,
                              float minY, int gridWidth, int gridHeight) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= n) {
        return;
    }

    int cellX;
    int cellY;
    getCellCoordinates(x[point], y[point], minX, minY, epsilon, gridWidth,
                       gridHeight, cellX, cellY);

    const float epsilonSquared = epsilon * epsilon;
    int count = 0;

    // With cell width epsilon, every point within epsilon is in this 3x3 area.
    const int firstCellX = cellX > 0 ? cellX - 1 : 0;
    const int lastCellX = cellX + 1 < gridWidth ? cellX + 1 : gridWidth - 1;
    const int firstCellY = cellY > 0 ? cellY - 1 : 0;
    const int lastCellY = cellY + 1 < gridHeight ? cellY + 1 : gridHeight - 1;

    for (int neighborCellY = firstCellY; neighborCellY <= lastCellY;
         ++neighborCellY) {
        for (int neighborCellX = firstCellX; neighborCellX <= lastCellX;
             ++neighborCellX) {
            const int cell = neighborCellY * gridWidth + neighborCellX;
            for (int other = cellHeads[cell]; other != -1;
                 other = nextPoint[other]) {
                const float dx = x[point] - x[other];
                const float dy = y[point] - y[other];
                if (dx * dx + dy * dy <= epsilonSquared) {
                    ++count;
                }
            }
        }
    }

    neighborCounts[point] = count;
    corePoints[point] = count >= minPoints ? 1 : 0;
}

// =============================================
// 2. INITIALIZE CLUSTERS
// =============================================

__global__ void initializeClusters(const int* corePoints, int* labels,
                                   int n) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point < n) {
        labels[point] = corePoints[point] ? point : -1;
    }
}

// =============================================
// 3. PROPAGATE CLUSTER LABELS
// =============================================

__global__ void propagateClusters(
    const float* x, const float* y, const int* cellHeads,
    const int* nextPoint, const int* corePoints, const int* oldLabels,
    int* newLabels, int* changed, int n, float epsilon, float minX,
    float minY, int gridWidth, int gridHeight) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= n) {
        return;
    }
    if (!corePoints[point]) {
        newLabels[point] = -1;
        return;
    }

    int cellX;
    int cellY;
    getCellCoordinates(x[point], y[point], minX, minY, epsilon, gridWidth,
                       gridHeight, cellX, cellY);

    const float epsilonSquared = epsilon * epsilon;
    int smallestLabel = oldLabels[point];
    const int firstCellX = cellX > 0 ? cellX - 1 : 0;
    const int lastCellX = cellX + 1 < gridWidth ? cellX + 1 : gridWidth - 1;
    const int firstCellY = cellY > 0 ? cellY - 1 : 0;
    const int lastCellY = cellY + 1 < gridHeight ? cellY + 1 : gridHeight - 1;

    for (int neighborCellY = firstCellY; neighborCellY <= lastCellY;
         ++neighborCellY) {
        for (int neighborCellX = firstCellX; neighborCellX <= lastCellX;
             ++neighborCellX) {
            const int cell = neighborCellY * gridWidth + neighborCellX;
            for (int other = cellHeads[cell]; other != -1;
                 other = nextPoint[other]) {
                if (!corePoints[other]) {
                    continue;
                }

<<<<<<< HEAD
    CUDA_CHECK(cudaMalloc((void**)&NeighborCount, (n * sizeof(int))));
    CUDA_CHECK(cudaMalloc((void**)&in_arrayX, (n * sizeof(float))));
    CUDA_CHECK(cudaMalloc((void**)&in_arrayY, (n * sizeof(float))));


    CUDA_CHECK(cudaMemcpy(in_arrayX, arrayOfPointsX, n * sizeof(float), cudaMemcpyHostToDevice)); 
    CUDA_CHECK(cudaMemcpy(in_arrayY, arrayOfPointsY, n * sizeof(float), cudaMemcpyHostToDevice));

    
    int blockSize = (n + numThreads - 1) / numThreads; 


    cudaEventRecord(start); 

    findNeighbors<<<blockSize, numThreads>>>(in_arrayX, in_arrayY, NeighborCount, n, epsilon, minPnt); 


    cudaDevice Synchronize(); 





    cudaEventRecord(stop); 

    cudaEventSynchronize(stop); 

    cudaEventElapsedTime(&normalTime, start, stop);


    cudaDeviceSynchronize();


    CUDA_CHECK(cudaMemcpy(arrayOfNeighborsCount, NeighborCount, n * sizeof(int), cudaMemcpyDeviceToHost)); 


    cout << "Total time spent on normal: " << normalTime << endl;

    for(int i = 0; i < n; i++){
        cout << arrayOfNeighborsCount[i] << endl;
=======
                const float dx = x[point] - x[other];
                const float dy = y[point] - y[other];
                if (dx * dx + dy * dy <= epsilonSquared &&
                    oldLabels[other] < smallestLabel) {
                    smallestLabel = oldLabels[other];
                }
            }
        }
>>>>>>> f5d66f9b3c67eeb561711a254599c039df80376f
    }

    newLabels[point] = smallestLabel;
    if (smallestLabel != oldLabels[point]) {
        atomicExch(changed, 1);
    }
}

// =============================================
// 4. ASSIGN BORDER POINTS AND NOISE
// =============================================

__global__ void assignBorderPoints(
    const float* x, const float* y, const int* cellHeads,
    const int* nextPoint, const int* corePoints, const int* clusterLabels,
    int* finalLabels, int n, float epsilon, float minX, float minY,
    int gridWidth, int gridHeight) {
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= n) {
        return;
    }
    if (corePoints[point]) {
        finalLabels[point] = clusterLabels[point];
        return;
    }

    int cellX;
    int cellY;
    getCellCoordinates(x[point], y[point], minX, minY, epsilon, gridWidth,
                       gridHeight, cellX, cellY);

    const float epsilonSquared = epsilon * epsilon;
    int assignedCluster = -1;
    const int firstCellX = cellX > 0 ? cellX - 1 : 0;
    const int lastCellX = cellX + 1 < gridWidth ? cellX + 1 : gridWidth - 1;
    const int firstCellY = cellY > 0 ? cellY - 1 : 0;
    const int lastCellY = cellY + 1 < gridHeight ? cellY + 1 : gridHeight - 1;

    for (int neighborCellY = firstCellY; neighborCellY <= lastCellY;
         ++neighborCellY) {
        for (int neighborCellX = firstCellX; neighborCellX <= lastCellX;
             ++neighborCellX) {
            const int cell = neighborCellY * gridWidth + neighborCellX;
            for (int other = cellHeads[cell]; other != -1;
                 other = nextPoint[other]) {
                if (!corePoints[other]) {
                    continue;
                }

                const float dx = x[point] - x[other];
                const float dy = y[point] - y[other];
                if (dx * dx + dy * dy <= epsilonSquared &&
                    (assignedCluster == -1 ||
                     clusterLabels[other] < assignedCluster)) {
                    assignedCluster = clusterLabels[other];
                }
            }
        }
    }

    finalLabels[point] = assignedCluster == -1 ? -2 : assignedCluster;
}

}  // namespace

// =============================================
// MAIN
// =============================================

int main() {
    // INPUT
    int n = 0;
    int minPoints = 0;
    std::cout << "Enter the number of elements desired: ";
    if (!(std::cin >> n) || n <= 0) {
        std::cerr << "Invalid number of elements.\n";
        return EXIT_FAILURE;
    }

    std::cout << "Enter min points: ";
    if (!(std::cin >> minPoints) || minPoints <= 0) {
        std::cerr << "Invalid min points.\n";
        return EXIT_FAILURE;
    }

    try {
        // GENERATE DATA
        std::vector<float> x(static_cast<std::size_t>(n));
        std::vector<float> y(static_cast<std::size_t>(n));
        std::srand(0);
        for (int i = 0; i < n; ++i) {
            x[i] = static_cast<float>(std::rand() % 1000) / 100.0f;
            y[i] = static_cast<float>(std::rand() % 1000) / 100.0f;
        }

        // COMPUTE SPATIAL GRID BOUNDS
        float minX = x[0];
        float maxX = x[0];
        float minY = y[0];
        float maxY = y[0];
        for (int i = 1; i < n; ++i) {
            minX = std::min(minX, x[i]);
            maxX = std::max(maxX, x[i]);
            minY = std::min(minY, y[i]);
            maxY = std::max(maxY, y[i]);
        }

        const double widthInCells =
            std::ceil((static_cast<double>(maxX) - minX) / EPSILON) + 1.0;
        const double heightInCells =
            std::ceil((static_cast<double>(maxY) - minY) / EPSILON) + 1.0;
        if (widthInCells > std::numeric_limits<int>::max() ||
            heightInCells > std::numeric_limits<int>::max()) {
            throw std::runtime_error("Spatial grid dimensions are too large.");
        }
        const int gridWidth = static_cast<int>(widthInCells);
        const int gridHeight = static_cast<int>(heightInCells);
        if (gridWidth > std::numeric_limits<int>::max() / gridHeight) {
            throw std::runtime_error("Spatial grid contains too many cells.");
        }
        const std::size_t cellCount =
            static_cast<std::size_t>(gridWidth) * gridHeight;

        // SELECT CUDA DEVICE
        int device = 0;
        cudaDeviceProp properties;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        if (THREADS_PER_BLOCK > properties.maxThreadsPerBlock) {
            throw std::runtime_error(
                "The CUDA device does not support 256 threads per block.");
        }

        const int blocks = (n - 1) / THREADS_PER_BLOCK + 1;
        if (blocks > properties.maxGridSize[0]) {
            throw std::runtime_error(
                "The dataset is too large for this CUDA device.");
        }

        const std::size_t pointFloatBytes =
            static_cast<std::size_t>(n) * sizeof(float);
        const std::size_t pointIntBytes =
            static_cast<std::size_t>(n) * sizeof(int);
        const std::size_t cellBytes = cellCount * sizeof(int);

        float* deviceX = nullptr;
        float* deviceY = nullptr;
        int* deviceCellHeads = nullptr;
        int* deviceNextPoint = nullptr;
        int* deviceNeighborCounts = nullptr;
        int* deviceCorePoints = nullptr;
        int* deviceLabelsA = nullptr;
        int* deviceLabelsB = nullptr;
        int* deviceFinalLabels = nullptr;
        int* deviceChanged = nullptr;

        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceX),
                              pointFloatBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceY),
                              pointFloatBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceCellHeads),
                              cellBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceNextPoint),
                              pointIntBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceNeighborCounts),
                              pointIntBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceCorePoints),
                              pointIntBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceLabelsA),
                              pointIntBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceLabelsB),
                              pointIntBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceFinalLabels),
                              pointIntBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceChanged),
                              sizeof(int)));

        std::vector<int> emptyCellHeads(cellCount, -1);
        std::vector<int> neighborCounts(static_cast<std::size_t>(n));
        std::vector<int> corePoints(static_cast<std::size_t>(n));
        std::vector<int> finalLabels(static_cast<std::size_t>(n));

        // 1. BUILD SPATIAL INDEX AND FIND CORE POINTS
        const auto start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(deviceX, x.data(), pointFloatBytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(deviceY, y.data(), pointFloatBytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(deviceCellHeads, emptyCellHeads.data(), cellBytes,
                              cudaMemcpyHostToDevice));

        buildSpatialIndex<<<blocks, THREADS_PER_BLOCK>>>(
            deviceX, deviceY, deviceCellHeads, deviceNextPoint, n, minX, minY,
            EPSILON, gridWidth, gridHeight);
        CUDA_CHECK(cudaGetLastError());

        findNeighbors<<<blocks, THREADS_PER_BLOCK>>>(
            deviceX, deviceY, deviceCellHeads, deviceNextPoint,
            deviceNeighborCounts, deviceCorePoints, n, minPoints, EPSILON,
            minX, minY, gridWidth, gridHeight);
        CUDA_CHECK(cudaGetLastError());

        // 2. INITIALIZE AND PROPAGATE CLUSTER LABELS
        initializeClusters<<<blocks, THREADS_PER_BLOCK>>>(
            deviceCorePoints, deviceLabelsA, n);
        CUDA_CHECK(cudaGetLastError());

        int* oldLabels = deviceLabelsA;
        int* newLabels = deviceLabelsB;
        int iterations = 0;
        int changed = 0;
        do {
            CUDA_CHECK(cudaMemset(deviceChanged, 0, sizeof(int)));
            propagateClusters<<<blocks, THREADS_PER_BLOCK>>>(
                deviceX, deviceY, deviceCellHeads, deviceNextPoint,
                deviceCorePoints, oldLabels, newLabels, deviceChanged, n,
                EPSILON, minX, minY, gridWidth, gridHeight);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&changed, deviceChanged, sizeof(int),
                                  cudaMemcpyDeviceToHost));

            std::swap(oldLabels, newLabels);
            ++iterations;
            if (changed && iterations >= n) {
                throw std::runtime_error(
                    "Cluster label propagation did not converge.");
            }
        } while (changed);

        // 3. ASSIGN BORDER POINTS AND COPY RESULTS
        assignBorderPoints<<<blocks, THREADS_PER_BLOCK>>>(
            deviceX, deviceY, deviceCellHeads, deviceNextPoint,
            deviceCorePoints, oldLabels, deviceFinalLabels, n, EPSILON, minX,
            minY, gridWidth, gridHeight);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(neighborCounts.data(), deviceNeighborCounts,
                              pointIntBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(corePoints.data(), deviceCorePoints,
                              pointIntBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(finalLabels.data(), deviceFinalLabels,
                              pointIntBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto end = std::chrono::steady_clock::now();

        // RELEASE DEVICE MEMORY
        CUDA_CHECK(cudaFree(deviceX));
        CUDA_CHECK(cudaFree(deviceY));
        CUDA_CHECK(cudaFree(deviceCellHeads));
        CUDA_CHECK(cudaFree(deviceNextPoint));
        CUDA_CHECK(cudaFree(deviceNeighborCounts));
        CUDA_CHECK(cudaFree(deviceCorePoints));
        CUDA_CHECK(cudaFree(deviceLabelsA));
        CUDA_CHECK(cudaFree(deviceLabelsB));
        CUDA_CHECK(cudaFree(deviceFinalLabels));
        CUDA_CHECK(cudaFree(deviceChanged));

        // SUMMARIZE AND SAVE RESULTS
        std::set<int> clusters;
        int coreCount = 0;
        int noiseCount = 0;
        for (int i = 0; i < n; ++i) {
            coreCount += corePoints[i];
            if (finalLabels[i] == -2) {
                ++noiseCount;
            } else if (finalLabels[i] >= 0) {
                clusters.insert(finalLabels[i]);
            }
        }

        std::ofstream output("dbscan_cuda_spatial_results.csv");
        if (!output) {
            throw std::runtime_error("Could not create the result CSV.");
        }
        output << "x,y,cluster\n";
        for (int i = 0; i < n; ++i) {
            output << x[i] << ',' << y[i] << ',' << finalLabels[i] << '\n';
        }

        const double elapsedMs =
            std::chrono::duration<double, std::milli>(end - start).count();
        const int displayedCounts = std::min(n, 10);
        std::cout << "\nCUDA DBSCAN with spatial partitioning\n"
                  << "GPU: " << properties.name << '\n'
                  << "Points: " << n << '\n'
                  << "Epsilon: " << EPSILON << '\n'
                  << "Grid cells: " << gridWidth << " x " << gridHeight
                  << '\n'
                  << "Neighbor counts (first " << displayedCounts
                  << "; -1 means non-core):";
        for (int i = 0; i < displayedCounts; ++i) {
            std::cout << ' '
                      << (corePoints[i] ? neighborCounts[i] : -1);
        }
        std::cout << '\n'
                  << "Core points: " << coreCount << '\n'
                  << "Clusters: " << clusters.size() << '\n'
                  << "Noise points: " << noiseCount << '\n'
                  << "Propagation iterations: " << iterations << '\n'
                  << "Execution time: " << elapsedMs << " ms\n"
                  << "Saved dbscan_cuda_spatial_results.csv\n";
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
