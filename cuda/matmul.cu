// matmul.cu
//
// Part 1 of gpu-inference-bench: square matrix multiply (C = A x B) on the GPU,
// written three ways so you can see why GPU memory matters.
//
//   1. naive      - every thread reads its whole row of A and column of B
//                   straight from global memory (the slow, big memory).
//   2. tiled<T>   - each block copies T x T tiles of A and B into shared
//                   memory (small, fast, on-chip) and reuses them T times.
//   3. cublas     - NVIDIA's own tuned library, as the "best we could hope
//                   for" reference.
//
// For each matrix size the program:
//   - checks the GPU answer against a reference (CPU for small sizes,
//     cuBLAS for big ones) and reports the largest error,
//   - times the kernel with CUDA events (GPU-side clock),
//   - prints GFLOP/s and appends a row to a CSV file.
//
// Build:  make            (see Makefile; default target is sm_75 = Tesla T4)
// Run:    ./matmul --sizes 256,512,1024,2048 --repeats 10 --csv ../results/matmul.csv

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Error checking. Every CUDA call returns a status code; if we ignore it, a
// failure shows up later as a confusing wrong answer. These macros stop the
// program at the exact line that failed.
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                  \
                         cudaGetErrorString(err_), __FILE__, __LINE__);       \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

#define CUBLAS_CHECK(call)                                                    \
    do {                                                                      \
        cublasStatus_t st_ = (call);                                          \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                   \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n",                \
                         static_cast<int>(st_), __FILE__, __LINE__);          \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Kernel 1: naive.
// One thread computes one element C[row][col]. Matrices are row-major:
// element (r, c) of an n x n matrix lives at index r * n + c.
// For each output it reads 2n floats from global memory, so the whole
// multiply reads about 2n^3 floats. That memory traffic is the bottleneck.
// ---------------------------------------------------------------------------
__global__ void matmul_naive(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) {
            sum += A[row * n + k] * B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: tiled with shared memory.
// A block of TILE x TILE threads computes a TILE x TILE patch of C. It walks
// along the shared dimension one tile at a time:
//   1. every thread loads ONE element of A and ONE element of B into shared
//      memory (so the block loads two whole tiles together),
//   2. __syncthreads() waits until the whole tile is loaded,
//   3. each thread does TILE multiply-adds using only shared memory,
//   4. __syncthreads() again before the tile is overwritten.
// Each value loaded from global memory is now used TILE times instead of
// once, which cuts global memory traffic by a factor of about TILE.
// Out-of-range elements (when n is not a multiple of TILE) are loaded as 0,
// so they add nothing to the sum.
// ---------------------------------------------------------------------------
template <int TILE>
__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float sum = 0.0f;
    int num_tiles = (n + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;  // column of A this thread loads
        int b_row = t * TILE + ty;  // row of B this thread loads
        As[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
struct Options {
    std::vector<int> sizes{256, 512, 1024, 2048, 4096};
    int repeats = 10;
    int cpu_check_max = 1024;  // largest n checked on the CPU (it is slow)
    std::string csv = "results/matmul.csv";
};

static void usage(const char* prog) {
    std::printf(
        "Usage: %s [--sizes 256,512,1024] [--repeats N] [--cpu-check-max N] "
        "[--csv PATH]\n",
        prog);
}

static Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage(argv[0]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--sizes") {
            opt.sizes.clear();
            std::stringstream ss(next());
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) opt.sizes.push_back(std::stoi(item));
            }
        } else if (a == "--repeats") {
            opt.repeats = std::stoi(next());
        } else if (a == "--cpu-check-max") {
            opt.cpu_check_max = std::stoi(next());
        } else if (a == "--csv") {
            opt.csv = next();
        } else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            usage(argv[0]);
            std::exit(2);
        }
    }
    if (opt.sizes.empty() || opt.repeats < 1) {
        usage(argv[0]);
        std::exit(2);
    }
    return opt;
}

// CPU reference in double precision (i-k-j loop order is cache friendly).
static void matmul_cpu(const std::vector<float>& A, const std::vector<float>& B,
                       std::vector<float>& C, int n) {
    std::vector<double> acc(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            double a = A[static_cast<size_t>(i) * n + k];
            const float* brow = &B[static_cast<size_t>(k) * n];
            double* crow = &acc[static_cast<size_t>(i) * n];
            for (int j = 0; j < n; ++j) crow[j] += a * brow[j];
        }
    }
    for (size_t i = 0; i < acc.size(); ++i) C[i] = static_cast<float>(acc[i]);
}

static double max_abs_diff(const std::vector<float>& x, const std::vector<float>& y) {
    double m = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        m = std::max(m, std::fabs(static_cast<double>(x[i]) - y[i]));
    }
    return m;
}

// Times `launch` with CUDA events: 2 warm-up runs, then `repeats` timed runs.
// Returns the average milliseconds per run.
template <typename Launch>
static float time_ms(Launch launch, int repeats) {
    for (int i = 0; i < 2; ++i) launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return total / repeats;
}

static bool file_is_empty_or_missing(const std::string& path) {
    std::ifstream f(path);
    return !f.good() || f.peek() == std::ifstream::traits_type::eof();
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);

    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("GPU: %s (compute capability %d.%d, %d SMs)\n", prop.name,
                prop.major, prop.minor, prop.multiProcessorCount);

    bool write_header = file_is_empty_or_missing(opt.csv);
    std::ofstream csv(opt.csv, std::ios::app);
    if (!csv) {
        std::fprintf(stderr, "Cannot open %s for writing (does the folder exist?)\n",
                     opt.csv.c_str());
        return 1;
    }
    if (write_header) {
        csv << "gpu,kernel,n,block,time_ms,gflops,max_abs_err,checked_against,passed\n";
    }

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool all_passed = true;

    std::printf("%-10s %6s %6s %10s %10s %12s %s\n", "kernel", "n", "block",
                "time_ms", "GFLOP/s", "max_abs_err", "check");

    for (int n : opt.sizes) {
        size_t count = static_cast<size_t>(n) * n;
        size_t bytes = count * sizeof(float);
        std::vector<float> hA(count), hB(count), hC(count), hRef(count);
        for (auto& v : hA) v = dist(rng);
        for (auto& v : hB) v = dist(rng);

        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, bytes));
        CUDA_CHECK(cudaMalloc(&dB, bytes));
        CUDA_CHECK(cudaMalloc(&dC, bytes));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

        // cuBLAS assumes column-major storage. A row-major matrix read as
        // column-major is its transpose, so we ask cuBLAS for
        // C^T = B^T * A^T, which leaves C in row-major order for us.
        const float alpha = 1.0f, beta = 0.0f;
        auto launch_cublas = [&]() {
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                                     &alpha, dB, n, dA, n, &beta, dC, n));
        };

        // Reference answer: CPU for small n, cuBLAS for big n.
        std::string checked_against;
        if (n <= opt.cpu_check_max) {
            matmul_cpu(hA, hB, hRef, n);
            checked_against = "cpu";
        } else {
            launch_cublas();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hRef.data(), dC, bytes, cudaMemcpyDeviceToHost));
            checked_against = "cublas";
        }
        // Float32 sums of n products carry rounding error that grows with n;
        // a wrong index would give errors of order 1 or more.
        double tolerance = 1e-3 * std::sqrt(static_cast<double>(n));

        struct Kernel {
            std::string name;
            int block;
            std::function<void()> launch;
        };

        dim3 block16(16, 16), block32(32, 32);
        dim3 grid16((n + 15) / 16, (n + 15) / 16);
        dim3 grid32((n + 31) / 32, (n + 31) / 32);

        std::vector<Kernel> kernels = {
            {"naive", 16, [&]() { matmul_naive<<<grid16, block16>>>(dA, dB, dC, n); }},
            {"tiled", 16, [&]() { matmul_tiled<16><<<grid16, block16>>>(dA, dB, dC, n); }},
            {"tiled", 32, [&]() { matmul_tiled<32><<<grid32, block32>>>(dA, dB, dC, n); }},
            {"cublas", 0, launch_cublas},
        };

        for (auto& k : kernels) {
            // Correctness run.
            CUDA_CHECK(cudaMemset(dC, 0, bytes));
            k.launch();
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
            double err = max_abs_diff(hC, hRef);
            bool is_reference = (k.name == "cublas" && checked_against == "cublas");
            bool passed = err <= tolerance;
            if (!passed) all_passed = false;

            // Timing runs.
            float ms = time_ms(k.launch, opt.repeats);
            double gflops = 2.0 * n * static_cast<double>(n) * n / (ms * 1e6);

            std::printf("%-10s %6d %6d %10.3f %10.1f %12.2e %s\n", k.name.c_str(), n,
                        k.block, ms, gflops, err,
                        is_reference ? "(reference)" : (passed ? "ok" : "FAILED"));
            csv << '"' << prop.name << "\"," << k.name << ',' << n << ',' << k.block
                << ',' << ms << ',' << gflops << ',' << err << ','
                << (is_reference ? "self" : checked_against) << ','
                << (passed ? "true" : "false") << '\n';
        }

        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dC));
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    std::printf("\nResults appended to %s\n", opt.csv.c_str());
    if (!all_passed) {
        std::fprintf(stderr, "At least one kernel gave a wrong answer.\n");
        return 1;
    }
    return 0;
}
