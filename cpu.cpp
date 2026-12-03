#if __has_include(<omp.h>)
#include <omp.h>
#else
extern "C" {
double omp_get_wtime(void);
int omp_get_max_threads(void);
void omp_set_dynamic(int);
void omp_set_num_threads(int);
}
#endif
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

namespace {

struct Point {
    float x;
    float y;
};

struct DBSCANResult {
    std::vector<int> labels;
    std::vector<int> neighborResults;
    std::vector<unsigned char> core;
    int clusterCount;
    double elapsedMs;
};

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

int parsePositiveInt(const char* text, const char* name) {
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < 1 ||
        value > std::numeric_limits<int>::max()) {
        std::cerr << "Invalid " << name << ": " << text << '\n';
        std::exit(EXIT_FAILURE);
    }
    return static_cast<int>(value);
}

float distanceSquared(const Point& a, const Point& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return dx * dx + dy * dy;
}

int findRoot(std::atomic<int>* parent, int point) {
    int current = point;
    while (true) {
        int next = parent[current].load(std::memory_order_relaxed);
        if (next == current) {
            return current;
        }
        const int grandparent =
            parent[next].load(std::memory_order_relaxed);
        parent[current].compare_exchange_weak(
            next, grandparent, std::memory_order_relaxed);
        current = next;
    }
}

void unite(std::atomic<int>* parent, int a, int b) {
    while (true) {
        const int rootA = findRoot(parent, a);
        const int rootB = findRoot(parent, b);
        if (rootA == rootB) {
            return;
        }

        const int smallerRoot = rootA < rootB ? rootA : rootB;
        const int largerRoot = rootA < rootB ? rootB : rootA;
        int expected = largerRoot;
        if (parent[largerRoot].compare_exchange_weak(
                expected, smallerRoot, std::memory_order_relaxed)) {
            return;
        }
    }
}

DBSCANResult runOpenMP(const std::vector<Point>& points, float epsilon,
                       int minPoints, int threadCount) {
    const int n = static_cast<int>(points.size());
    const float epsilonSquared = epsilon * epsilon;
    DBSCANResult result{std::vector<int>(n, 0),
                        std::vector<int>(n, -1),
                        std::vector<unsigned char>(n, 0), 0, 0.0};
    std::unique_ptr<std::atomic<int>[]> parent(
        new std::atomic<int>[static_cast<std::size_t>(n)]);
    std::vector<int> rootToLabel(n, 0);

    omp_set_dynamic(0);
    omp_set_num_threads(threadCount);
    const double start = omp_get_wtime();

#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            int neighborCount = 0;
            for (int j = 0; j < n; ++j) {
                if (distanceSquared(points[i], points[j]) <= epsilonSquared) {
                    ++neighborCount;
                }
            }
            result.neighborResults[i] =
                neighborCount < minPoints ? -1 : neighborCount;
            result.core[i] = result.neighborResults[i] >= 0;
            parent[i].store(i, std::memory_order_relaxed);
        }

#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            if (!result.core[i]) {
                continue;
            }
            for (int j = i + 1; j < n; ++j) {
                if (result.core[j] &&
                    distanceSquared(points[i], points[j]) <= epsilonSquared) {
                    unite(parent.get(), i, j);
                }
            }
        }

#pragma omp single
        {
            for (int i = 0; i < n; ++i) {
                if (result.core[i] &&
                    findRoot(parent.get(), i) == i) {
                    rootToLabel[i] = ++result.clusterCount;
                }
            }
        }

#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            int smallestRoot = n;
            if (result.core[i]) {
                smallestRoot = findRoot(parent.get(), i);
            } else {
                for (int j = 0; j < n; ++j) {
                    if (result.core[j] &&
                        distanceSquared(points[i], points[j]) <=
                            epsilonSquared) {
                        const int root = findRoot(parent.get(), j);
                        if (root < smallestRoot) {
                            smallestRoot = root;
                        }
                    }
                }
            }
            if (smallestRoot != n) {
                result.labels[i] = rootToLabel[smallestRoot];
            }
        }
    }

    result.elapsedMs = (omp_get_wtime() - start) * 1000.0;
    return result;
}

std::vector<int> runSerial(const std::vector<Point>& points, float epsilon,
                           int minPoints) {
    const int n = static_cast<int>(points.size());
    const float epsilonSquared = epsilon * epsilon;
    std::vector<unsigned char> core(n, 0);
    std::vector<int> parent(n);
    std::vector<int> rootToLabel(n, 0);
    std::vector<int> labels(n, 0);

    for (int i = 0; i < n; ++i) {
        int neighborCount = 0;
        for (int j = 0; j < n; ++j) {
            if (distanceSquared(points[i], points[j]) <= epsilonSquared) {
                ++neighborCount;
            }
        }
        core[i] = neighborCount >= minPoints;
        parent[i] = i;
    }

    const auto findSerialRoot = [&parent](int point) {
        int root = point;
        while (parent[root] != root) {
            root = parent[root];
        }
        while (parent[point] != point) {
            const int next = parent[point];
            parent[point] = root;
            point = next;
        }
        return root;
    };

    for (int i = 0; i < n; ++i) {
        if (!core[i]) {
            continue;
        }
        for (int j = i + 1; j < n; ++j) {
            if (core[j] &&
                distanceSquared(points[i], points[j]) <= epsilonSquared) {
                int rootI = findSerialRoot(i);
                int rootJ = findSerialRoot(j);
                if (rootI != rootJ) {
                    const int smallerRoot = rootI < rootJ ? rootI : rootJ;
                    const int largerRoot = rootI < rootJ ? rootJ : rootI;
                    parent[largerRoot] = smallerRoot;
                }
            }
        }
    }

    int clusterCount = 0;
    for (int i = 0; i < n; ++i) {
        if (core[i] && findSerialRoot(i) == i) {
            rootToLabel[i] = ++clusterCount;
        }
    }

    for (int i = 0; i < n; ++i) {
        int smallestRoot = n;
        if (core[i]) {
            smallestRoot = findSerialRoot(i);
        } else {
            for (int j = 0; j < n; ++j) {
                if (core[j] &&
                    distanceSquared(points[i], points[j]) <= epsilonSquared) {
                    const int root = findSerialRoot(j);
                    if (root < smallestRoot) {
                        smallestRoot = root;
                    }
                }
            }
        }
        if (smallestRoot != n) {
            labels[i] = rootToLabel[smallestRoot];
        }
    }
    return labels;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc > 4) {
        std::cerr << "Usage: " << argv[0]
                  << " [epsilon=0.5] [threads=omp_max] [labels.csv]\n";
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
    const int threads = argc > 2
                            ? parsePositiveInt(argv[2], "threads")
                            : omp_get_max_threads();
    if (epsilon < 0.0f) {
        std::cerr << "epsilon must be non-negative\n";
        return EXIT_FAILURE;
    }

    std::vector<Point> points(n);
    std::srand(0);
    for (Point& point : points) {
        point.x = static_cast<float>(std::rand() % 1000) / 100.0f;
        point.y = static_cast<float>(std::rand() % 1000) / 100.0f;
    }

    const DBSCANResult result = runOpenMP(points, epsilon, minPoints, threads);
    const int verificationPoints = n < 512 ? n : 512;
    const std::vector<Point> verificationInput(
        points.begin(), points.begin() + verificationPoints);
    const DBSCANResult parallelVerification =
        runOpenMP(verificationInput, epsilon, minPoints, threads);
    const std::vector<int> serialVerification =
        runSerial(verificationInput, epsilon, minPoints);
    if (parallelVerification.labels != serialVerification) {
        std::cerr << "Serial verification failed\n";
        return EXIT_FAILURE;
    }

    int coreCount = 0;
    int noiseCount = 0;
    for (int i = 0; i < n; ++i) {
        coreCount += result.core[i] != 0;
        noiseCount += result.labels[i] == 0;
    }

    const std::size_t displayedResults =
        result.neighborResults.size() < 10 ? result.neighborResults.size() : 10;
    std::cout << "CPU: OpenMP (" << threads << " threads)\n"
              << "Points: " << n << ", epsilon: " << epsilon
              << ", min_points: " << minPoints << '\n'
              << "CPU neighbor-count output (first " << displayedResults
              << "; -1 means below min_points):";
    for (std::size_t i = 0; i < displayedResults; ++i) {
        std::cout << ' ' << result.neighborResults[i];
    }
    std::cout << '\n'
              << "Clusters: " << result.clusterCount << ", core points: "
              << coreCount << ", noise points: " << noiseCount << '\n'
              << "OpenMP time: " << result.elapsedMs << " ms\n"
              << "Serial verification passed for " << verificationPoints
              << " points\n";

    if (argc > 3) {
        std::ofstream labelsFile(argv[3]);
        if (!labelsFile) {
            std::cerr << "Could not open labels output file: " << argv[3]
                      << '\n';
            return EXIT_FAILURE;
        }
        labelsFile << "point_index,cluster_id\n";
        for (int i = 0; i < n; ++i) {
            labelsFile << i << ',' << result.labels[i] << '\n';
        }
        if (!labelsFile) {
            std::cerr << "Failed while writing labels output file: " << argv[3]
                      << '\n';
            return EXIT_FAILURE;
        }
    }

    return EXIT_SUCCESS;
}
