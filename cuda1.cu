#include <stdio.h> 
#include <cuda.h> 
#include <string> 
#include <random> 
#include <cstdlib> 
#include <stdlib.h> 
#include <ctime>
#include <vector> 
#include <cuda_runtime.h> 
#include <iostream>  



#define CUDA_CHECK(err) { \
    if(err != cudaSuccess) { \
    std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
    << "at " << __FILE__ << ":" << __LINE__ << endl; \
    exit(EXIT_FAILURE); \
    } \
}


__global__ void findNeighbors(const float* x, const float* y, int* neighborCount, int N, float epsilon, int minPnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N)
        return;

    int count = 0;

    float xi = x[i];
    float yi = y[i];

    float epsilonSquared = epsilon * epsilon;

    for (int j = 0; j < N; j++) {

        float dx = xi - x[j];
        float dy = yi - y[j];

        float distanceSquared = dx*dx + dy*dy;

        if (distanceSquared <= epsilonSquared) {
            count++;
        }
    }
}
__global__ void initializeClusters(
    const int* corePoints,
    int* clusterLabels,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    clusterLabels[i] = corePoints[i] ? i : -1;
}
__global__ void propagateClusters(
    const float* x,
    const float* y,
    const int* corePoints,
    const int* oldLabels,
    int* newLabels,
    int* changed,
    int N,
    float epsilon
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    if (!corePoints[i]) {
        newLabels[i] = -1;
        return;
    }

    float xi = x[i];
    float yi = y[i];

    float epsilonSquared = epsilon * epsilon;

    int smallestLabel = oldLabels[i];

    for (int j = 0; j < N; j++) {

        if (!corePoints[j]) continue;

        float dx = xi - x[j];
        float dy = yi - y[j];

        float distanceSquared = dx * dx + dy * dy;

        if (distanceSquared <= epsilonSquared &&
            oldLabels[j] < smallestLabel) {

            smallestLabel = oldLabels[j];
        }
    }

    newLabels[i] = smallestLabel;

    if (smallestLabel != oldLabels[i]) {
        atomicExch(changed, 1);
    }
}
__global__ void assignBorderPoints(
    const float* x,
    const float* y,
    const int* corePoints,
    const int* clusterLabels,
    int* finalLabels,
    int N,
    float epsilon
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    if (corePoints[i]) {
        finalLabels[i] = clusterLabels[i];
        return;
    }

    float xi = x[i];
    float yi = y[i];

    float epsilonSquared = epsilon * epsilon;

    int assignedCluster = -1;

    for (int j = 0; j < N; j++) {

        if (!corePoints[j]) continue;

        float dx = xi - x[j];
        float dy = yi - y[j];

        float distanceSquared = dx * dx + dy * dy;

        if (distanceSquared <= epsilonSquared) {

            int neighborCluster = clusterLabels[j];

            if (assignedCluster == -1 ||
                neighborCluster < assignedCluster) {

                assignedCluster = neighborCluster;
            }
        }
    }

    finalLabels[i] = assignedCluster;
}
__global__ void identifyNoise(
    int* finalLabels,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    if (finalLabels[i] == -1) {
        finalLabels[i] = -2;
    }
}

    if(count < minPnt) {
        neighborCount[i] = -1; 
    }
    else {
        neighborCount[i] = count;
    }
    






using namespace std; 


int main(int argc, char* argv[]) {

    srand(0); 

    float normalTime; 

    float epsilon = .5; 
    int n, numThreads, minPnt; 

    cudaEvent_t start, stop; 

    cudaEventCreate(&start); 
    cudaEventCreate(&stop); 

    cout << "Enter the number of elements desired: ";

    cin >> n; 

    cout << "Enter min points: "; 

    cin >> minPnt; 

    numThreads = 256; 

    float* arrayOfPointsX = (float*) malloc(n * sizeof(float));
    float* arrayOfPointsY = (float*) malloc(n * sizeof(float));
    int* arrayOfNeighborsCount = (int*) malloc(n*sizeof(int)); 

    for(int i = 0; i < n; i++) {

        arrayOfPointsX[i] = (float)(rand() % 1000) / 100;
        arrayOfPointsY[i] = (float)(rand() % 1000) / 100;
        cout << "x: " << arrayOfPointsX[i] << " "; 
        cout << "y: " << arrayOfPointsY[i] << endl;


    }


    float* in_arrayY; 
    float* in_arrayX;
    int* NeighborCount;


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
    }

    


    cudaFree(in_arrayX);
    cudaFree(in_arrayY);
    cudaFree(NeighborCount);  


    




    return 0; 
}

