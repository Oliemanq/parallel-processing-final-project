
#include <iostream>
#include <fstream>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <cmath>
#include <set>
#include <cstdlib>
#include <iomanip>
#include <stdexcept>

using namespace std;

const int THREADS = 32;
const int N = 10000;
const float EPSILON = 2.0f;
const int MIN_PTS = 5;

// =============================================
// PARALLEL LOOP
// =============================================

template <typename Function>
void parallelFor(int n, Function function) {
    vector<thread> workers;

    for (int t = 0; t < THREADS; t++) {
        int start = n * t / THREADS;
        int end = n * (t + 1) / THREADS;

        workers.emplace_back([=, &function]() {
            for (int i = start; i < end; i++)
                function(i);
        });
    }

    for (auto& worker : workers)
        worker.join();
}

// =============================================
// GENERATE DATA
// =============================================

void generateData(vector<float>& x, vector<float>& y) {
    srand(0);

    for (int i = 0; i < N; i++) {
        x[i] = static_cast<float>(rand() % 1000) / 100.0f;
        y[i] = static_cast<float>(rand() % 1000) / 100.0f;
    }
}

// =============================================
// 1. FIND NEIGHBORS AND CORE POINTS
// =============================================

void findNeighbors(
    const vector<float>& x,
    const vector<float>& y,
    vector<int>& counts,
    vector<int>& core
) {
    float eps2 = EPSILON * EPSILON;

    parallelFor(N, [&](int i) {
        int count = 0;

        for (int j = 0; j < N; j++) {
            float dx = x[i] - x[j];
            float dy = y[i] - y[j];

            if (dx * dx + dy * dy <= eps2)
                count++;
        }

        counts[i] = count;
        core[i] = (count >= MIN_PTS);
    });
}

// =============================================
// 2. INITIALIZE CLUSTERS
// =============================================

void initializeClusters(
    const vector<int>& core,
    vector<int>& labels
) {
    parallelFor(N, [&](int i) {
        labels[i] = core[i] ? i : -1;
    });
}

// =============================================
// 3. PROPAGATE CLUSTER LABELS
// =============================================

int propagateClusters(
    const vector<float>& x,
    const vector<float>& y,
    const vector<int>& core,
    vector<int>& labels
) {
    vector<int> nextLabels(N);
    atomic<bool> changed(false);

    float eps2 = EPSILON * EPSILON;
    int iterations = 0;

    do {
        changed = false;

        parallelFor(N, [&](int i) {
            if (!core[i]) {
                nextLabels[i] = -1;
                return;
            }

            int smallest = labels[i];

            for (int j = 0; j < N; j++) {
                if (!core[j]) continue;

                float dx = x[i] - x[j];
                float dy = y[i] - y[j];

                if (dx * dx + dy * dy <= eps2)
                    smallest = min(smallest, labels[j]);
            }

            nextLabels[i] = smallest;

            if (smallest != labels[i])
                changed.store(true);
        });

        labels.swap(nextLabels);
        iterations++;

        if (iterations >= N && changed.load())
            throw runtime_error("Cluster propagation did not converge.");

    } while (changed.load());

    return iterations;
}

// =============================================
// 4. ASSIGN BORDER POINTS
// =============================================

void assignBorderPoints(
    const vector<float>& x,
    const vector<float>& y,
    const vector<int>& core,
    const vector<int>& labels,
    vector<int>& finalLabels
) {
    float eps2 = EPSILON * EPSILON;

    parallelFor(N, [&](int i) {
        if (core[i]) {
            finalLabels[i] = labels[i];
            return;
        }

        int cluster = -1;

        for (int j = 0; j < N; j++) {
            if (!core[j]) continue;

            float dx = x[i] - x[j];
            float dy = y[i] - y[j];

            if (dx * dx + dy * dy <= eps2) {
                if (cluster == -1 || labels[j] < cluster)
                    cluster = labels[j];
            }
        }

        finalLabels[i] = cluster;
    });
}

// =============================================
// 5. IDENTIFY NOISE
// =============================================

void identifyNoise(vector<int>& labels) {
    parallelFor(N, [&](int i) {
        if (labels[i] == -1)
            labels[i] = -2;
    });
}

// =============================================
// SAVE RESULTS
// =============================================

void saveResults(
    const vector<float>& x,
    const vector<float>& y,
    const vector<int>& labels
) {
    ofstream file("dbscan_results.csv");

    if (!file)
        throw runtime_error("Could not create CSV.");

    file << "x,y,cluster\n" << setprecision(9);

    for (int i = 0; i < N; i++)
        file << x[i] << "," << y[i] << "," << labels[i] << "\n";
}

// =============================================
// MAIN
// =============================================

int main() {
    try {
        vector<float> x(N), y(N);
        vector<int> counts(N), core(N);
        vector<int> labels(N), finalLabels(N);

        generateData(x, y);

        cout << "CPU DBSCAN - " << THREADS << " threads\n";
        cout << "Points: " << N << endl;

        auto start = chrono::high_resolution_clock::now();

        findNeighbors(x, y, counts, core);
        initializeClusters(core, labels);

        int iterations = propagateClusters(x, y, core, labels);

        assignBorderPoints(x, y, core, labels, finalLabels);
        identifyNoise(finalLabels);

        auto end = chrono::high_resolution_clock::now();

        set<int> clusters;
        int noise = 0, coreCount = 0;

        for (int i = 0; i < N; i++) {
            if (finalLabels[i] == -2)
                noise++;
            else if (finalLabels[i] >= 0)
                clusters.insert(finalLabels[i]);

            if (core[i])
                coreCount++;
        }

        saveResults(x, y, finalLabels);

        double time = chrono::duration<double, milli>(end - start).count();

        cout << "\nClusters: " << clusters.size() << endl;
        cout << "Core points: " << coreCount << endl;
        cout << "Noise points: " << noise << endl;
        cout << "Propagation iterations: " << iterations << endl;
        cout << "Execution time: " << time << " ms" << endl;
        cout << "Saved dbscan_results.csv\n";
    }
    catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }

    return 0;
}
