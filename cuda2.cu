#include <stdio.h> 
#include <cuda.h> 
#include <string> 
#include <random> 
#include <cerrno>
#include <climits>
#include <chrono>
#include <cstdlib> 
#include <stdlib.h> 
#include <ctime>
#include <vector> 
#include <cuda_runtime.h> 
#include <iostream>  


using namespace std; 

bool parsePositiveInt(const char* text, const char* name, int& value) {
	char* end = nullptr;
	errno = 0;
	const long parsed = strtol(text, &end, 10);
	if (errno != 0 || end == text || *end != '\0' || parsed < 1 ||
		parsed > INT_MAX) {
		cerr << "Invalid " << name << ": " << text << '\n';
		return false;
	}
	value = static_cast<int>(parsed);
	return true;
}

#define CUDA_CHECK(err) { \
    if(err != cudaSuccess) { \
    std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
    << "at " << __FILE__ << ":" << __LINE__ << endl; \
    exit(EXIT_FAILURE); \
    } \
}

__global__ void findNeighbors(
		const float* x, 
		const float* y, 
		int* neighborCount, 
		int* isCore,
		int* label,
		int N, 
		float epsilon, 
		int minPnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float epsilonSquared = epsilon * epsilon;

    if(i >= N) {

	    return; 
    }

    int count = 0; 
    
    for(int k = 0; k < N; k++) {
	    float dx = x[i] - x[k];
	    float dy = y[i] - y[k];

	    float distanceSquared = dx*dx + dy*dy; 

	    if(distanceSquared <= epsilonSquared) {
		    count++; 
	    }
    }



    neighborCount[i] = count; 

    if(count >= minPnt) {
	    isCore[i] = 1; 
	    label[i] = i; 
    }
    else {
	    isCore[i] = 0; 
	    label[i] = -1; 
    }

    
}


__global__ void propagateLabels(
		const float* x, 
		const float* y, 
		const int* isCore, 
		int* labels, 
		int* globalChanged, 
		int N, 
		float epsilon
		) {
	int i = blockIdx.x * blockDim.x + threadIdx.x; 
	if (i >= N) {
		return;
	}

	{
		float epsilonSquared = epsilon * epsilon; 
		int myLabel = labels[i]; 
		int newLabel = myLabel; 

		for(int j = 0; j < N; j++) {
			if(isCore[j] == 1) {
				float dx = x[i] - x[j];
				float dy = y[i] - y[j];
				float distanceSquared = dx*dx + dy*dy; 

				if(distanceSquared <= epsilonSquared) {
					int neighborLabel = labels[j]; 
					if(neighborLabel != -1 && (newLabel == -1 || neighborLabel < newLabel)) {
						newLabel = neighborLabel; 
					}
				}
			}
		}

		if (newLabel != myLabel) {
			labels[i] = newLabel; 
			atomicExch(globalChanged, 1);
		}
	}
}




float dbscanHost(
		const float* hostX, 
		const float* hostY, 
		int* hostLabels, 
		int n, 
		float epsilon, 
		int minPnt,
		int threadsPerBlock,
		double& calculationTimeMs
	       ){
	float* deviceY; 
	float* deviceX;
    int* deviceNeighborCount;
    int* deviceIsCore; 
    int* deviceLabels; 
    int* deviceChanged; 
	float seconds = 0.0f; 

	cudaEvent_t start, stop; 

	cudaEventCreate(&start); 
	cudaEventCreate(&stop); 





    CUDA_CHECK(cudaMalloc((void**)&deviceNeighborCount, (n * sizeof(int))));
    CUDA_CHECK(cudaMalloc((void**)&deviceX, (n * sizeof(float))));
    CUDA_CHECK(cudaMalloc((void**)&deviceY, (n * sizeof(float))));
    CUDA_CHECK(cudaMalloc((void**)&deviceIsCore, (n * sizeof(int))));
    CUDA_CHECK(cudaMalloc((void**)&deviceLabels, (n * sizeof(int))));
    CUDA_CHECK(cudaMalloc((void**)&deviceChanged, (sizeof(int))));


	const auto calculationStart = std::chrono::steady_clock::now();
	CUDA_CHECK(cudaMemcpy(deviceX, hostX, n * sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(deviceY, hostY, n * sizeof(float), cudaMemcpyHostToDevice));


    



	int blocks = (n - 1) / threadsPerBlock + 1;

	cudaEventRecord(start, 0);

	findNeighbors <<<blocks, threadsPerBlock>>> (
			deviceX, deviceY, deviceNeighborCount, deviceIsCore, deviceLabels, n, epsilon, minPnt); 

	

	 

	
	cudaDeviceSynchronize(); 


	int hostChanged = 1; 
	while (hostChanged) {
		hostChanged = 0; 
		CUDA_CHECK(cudaMemcpy(deviceChanged, &hostChanged, sizeof(int), cudaMemcpyHostToDevice)); 

		

		propagateLabels<<<blocks, threadsPerBlock>>> (
				deviceX, deviceY, deviceIsCore, deviceLabels, deviceChanged, n, epsilon
				); 
		
		cudaEventRecord(stop, 0); 
		CUDA_CHECK(cudaEventSynchronize(stop));

		


		cudaDeviceSynchronize(); 

		CUDA_CHECK(cudaMemcpy(&hostChanged, deviceChanged, sizeof(int), cudaMemcpyDeviceToHost)); 
	}


	

	CUDA_CHECK(cudaMemcpy(hostLabels, deviceLabels, n * sizeof(int), cudaMemcpyDeviceToHost)); 
	const auto calculationEnd = std::chrono::steady_clock::now();
	calculationTimeMs = std::chrono::duration<double, std::milli>(
		calculationEnd - calculationStart).count();

	cudaEventElapsedTime(&seconds, start, stop); 

	cudaFree(deviceX);
    cudaFree(deviceY);
    cudaFree(deviceNeighborCount);  


	return seconds; 

}


using namespace std; 


int main(int argc, char* argv[]) {
	if (argc != 4) {
		cerr << "Usage: " << argv[0] << " THREADS ELEMENTS MIN_POINTS\n";
		return EXIT_FAILURE;
	}

	int threadsPerBlock;
	int n;
	int minPnt;
	if (!parsePositiveInt(argv[1], "thread count", threadsPerBlock) ||
		!parsePositiveInt(argv[2], "element count", n) ||
		!parsePositiveInt(argv[3], "min points", minPnt)) {
		return EXIT_FAILURE;
	}

	int device = 0;
	cudaDeviceProp properties;
	CUDA_CHECK(cudaGetDevice(&device));
	CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
	if (threadsPerBlock > properties.maxThreadsPerBlock) {
		cerr << "Thread count exceeds the CUDA device's block limit.\n";
		return EXIT_FAILURE;
	}
	const int blocks = (n - 1) / threadsPerBlock + 1;
	if (blocks > properties.maxGridSize[0]) {
		cerr << "Dataset is too large for this CUDA device.\n";
		return EXIT_FAILURE;
	}

    srand(0);
	
	clock_t start = clock();
	
	float kSeconds = 0.0; 
	double calculationTimeMs = 0.0;


	float epsilon = .5;

    float* hostX = (float*) malloc(n * sizeof(float));
    float* hostY = (float*) malloc(n * sizeof(float));
	int* hostLabeled = (int*) malloc(n * sizeof(int)); 

    for(int i = 0; i < n; i++) {

        hostX[i] = (float)(rand() % 1000) / 100;
        hostY[i] = (float)(rand() % 1000) / 100;
        cout << "x: " << hostX[i] << " "; 
        cout << "y: " << hostY[i] << endl;


    }


    

	kSeconds = dbscanHost(hostX, hostY, hostLabeled, n, epsilon, minPnt,
						  threadsPerBlock, calculationTimeMs);

	kSeconds /= 1000; 

	for(int i = 0; i < n; i++) {
		cout << hostLabeled[i] << endl;
	}

	clock_t end = clock(); 

	double seconds = (double)(end - start) / CLOCKS_PER_SEC;

	cout << "Total program time: " << seconds << endl; 
	cout << "Total Kernal time: " << kSeconds << endl;
	cout << "Calculation time including transfers: "
		 << calculationTimeMs << " ms" << endl;


    return 0; 
}
