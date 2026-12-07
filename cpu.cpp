
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <set>
#include <cstdlib>
#include <stdexcept>
#include <iomanip>
#include <cerrno>
#include <limits>

using namespace std;

bool parsePositiveInt(const char* text, const char* name, int& value) {
    char* end = nullptr;
    errno = 0;
    const long parsed = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed < 1 ||
        parsed > numeric_limits<int>::max()) {
        cerr << "Invalid " << name << ": " << text << '\n';
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

int main(int argc, char* argv[]) {
    if (argc != 4) {
        cerr << "Usage: " << argv[0] << " THREADS ELEMENTS MIN_POINTS\n";
        return 1;
    }

    int threads;
    int n;
    int minPnt;
    if (!parsePositiveInt(argv[1], "thread count", threads) ||
        !parsePositiveInt(argv[2], "element count", n) ||
        !parsePositiveInt(argv[3], "min points", minPnt)) {
        return 1;
    }
    (void)threads;

    srand(0);

    float epsilon = 0.5f;

    vector<float> x(n), y(n);
    vector<int> neighborCount(n);
    vector<int> labels(n), nextLabels(n), finalLabels(n);

    // Generate points
    for (int i = 0; i < n; i++) {
        x[i] = (float)(rand() % 1000) / 100;
        y[i] = (float)(rand() % 1000) / 100;
    }

    float epsilonSquared = epsilon * epsilon;

    auto start = chrono::high_resolution_clock::now();

    // =========================================
    // 1. FIND NEIGHBORS AND CORE POINTS
    // =========================================

    for (int i = 0; i < n; i++) {
        int count = 0;

        for (int j = 0; j < n; j++) {
            float dx = x[i] - x[j];
            float dy = y[i] - y[j];

            if (dx * dx + dy * dy <= epsilonSquared)
                count++;
        }

        neighborCount[i] = (count < minPnt) ? -1 : count;
    }

    // =========================================
    // 2. INITIALIZE CLUSTERS
    // =========================================

    for (int i = 0; i < n; i++) {
        labels[i] = (neighborCount[i] == -1) ? -1 : i;
    }

    // =========================================
    // 3. PROPAGATE CLUSTER LABELS
    // =========================================

    bool changed;
    int iterations = 0;

    do {
        changed = false;

        for (int i = 0; i < n; i++) {
            if (neighborCount[i] == -1) {
                nextLabels[i] = -1;
                continue;
            }

            int smallest = labels[i];

            for (int j = 0; j < n; j++) {
                if (neighborCount[j] == -1)
                    continue;

                float dx = x[i] - x[j];
                float dy = y[i] - y[j];

                if (dx * dx + dy * dy <= epsilonSquared) {
                    if (labels[j] < smallest)
                        smallest = labels[j];
                }
            }

            nextLabels[i] = smallest;

            if (smallest != labels[i])
                changed = true;
        }

        labels.swap(nextLabels);
        iterations++;

        if (iterations >= n && changed)
            throw runtime_error("Cluster propagation did not converge.");

    } while (changed);

    // =========================================
    // 4. ASSIGN BORDER POINTS
    // =========================================

    for (int i = 0; i < n; i++) {
        if (neighborCount[i] != -1) {
            finalLabels[i] = labels[i];
            continue;
        }

        int cluster = -1;

        for (int j = 0; j < n; j++) {
            if (neighborCount[j] == -1)
                continue;

            float dx = x[i] - x[j];
            float dy = y[i] - y[j];

            if (dx * dx + dy * dy <= epsilonSquared) {
                if (cluster == -1 || labels[j] < cluster)
                    cluster = labels[j];
            }
        }

        finalLabels[i] = cluster;
    }

    // =========================================
    // 5. IDENTIFY NOISE
    // =========================================

    for (int i = 0; i < n; i++) {
        if (finalLabels[i] == -1)
            finalLabels[i] = -2;
    }

    auto end = chrono::high_resolution_clock::now();

    // =========================================
    // RESULTS
    // =========================================

    set<int> clusters;
    int noise = 0;
    int coreCount = 0;

    for (int i = 0; i < n; i++) {
        if (finalLabels[i] == -2)
            noise++;
        else
            clusters.insert(finalLabels[i]);

        if (neighborCount[i] != -1)
            coreCount++;
    }

    double totalTime =
        chrono::duration<double, milli>(end - start).count();

    cout << "\nSerial CPU DBSCAN Results\n";
    cout << "Points: " << n << endl;
    cout << "Core points: " << coreCount << endl;
    cout << "Clusters: " << clusters.size() << endl;
    cout << "Noise points: " << noise << endl;
    cout << "Propagation iterations: " << iterations << endl;
    cout << "Execution time: " << totalTime << " ms\n";

    // Save CSV
    ofstream file("dbscan_serial_results.csv");

    file << "x,y,cluster\n" << setprecision(9);

    for (int i = 0; i < n; i++)
        file << x[i] << "," << y[i] << "," << finalLabels[i] << "\n";

    file.close();

    cout << "Saved dbscan_serial_results.csv\n";

    return 0;
}
