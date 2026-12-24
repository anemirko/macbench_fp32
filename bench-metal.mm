#include "adaptive.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <mach/mach_time.h>

using namespace std;

enum class Backend { Metal, Accelerate, Hybrid, All };

enum class Axis { Rows, Columns, K, Auto };

static const char* axis_name(Axis axis) {
    switch (axis) {
        case Axis::Rows: return "rows";
        case Axis::Columns: return "columns";
        case Axis::K: return "k";
        case Axis::Auto: return "auto";
    }
}

struct Options {
    bool adaptive = false;
    AdaptiveConfig balance;
    Axis axis = Axis::Rows;
    int n = 4096;
    int iterations = 5;
    Backend backend = Backend::Metal;
    double cpu_share = -1.0;
    bool auto_tune = false;
    bool diagnose = false;
    bool sweep = false;
    bool verbose = false;
};

// Parses a strictly positive integer argument; returns false on any garbage.
static bool parse_positive(const char* s, int& out) {
    char* end = nullptr;
    long parsed = strtol(s, &end, 10);
    if (*end != '\0' || end == s || parsed <= 0 || parsed > INT_MAX) {
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

static void usage(const char* program) {
    cout << "Usage: " << program << " [n] [iterations] [options]\n"
         << "Defaults: 4096, 5 iterations, Metal, row partitioning\n\n"
         << "  --backend metal|accelerate|hybrid|all\n"
         << "  --verbose, -v    Show individual samples and tuning details\n"
         << "  --version        Print the benchmark version\n\n"
         << "Hybrid and all:\n"
         << "  --partition rows|columns|k|auto\n"
         << "  --cpu-share F    Set the CPU fraction (0 < F < 1)\n"
         << "  --auto-tune      Search for a CPU fraction (default)\n"
         << "  --sweep          Use a wider search instead\n"
         << "  --diagnose       Compare identical slices alone and together\n"
         << "  --adaptive       Adjust the split between products (default axis: auto)\n"
         << "  --adaptive-threshold F   Imbalance trigger [0,1], default 0.03\n"
         << "  --adaptive-window N      Valid samples (2-50), default 50\n"
         << "  --adaptive-max-interval N  Maximum check interval, default 64\n"
         << "  --adaptive-max-step F    Fraction per update (0,1], default 0.05\n"
         << "  --adaptive-smoothing F   Fraction of correction (0,1], default 0.5\n";
}

static bool parse_options(int argc, char** argv, Options& options) {
    int positional = 0;
    bool partition_given = false;
    bool adaptive_parameters = false;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--backend" && i + 1 < argc) {
            string backend = argv[++i];
            if (backend == "metal") options.backend = Backend::Metal;
            else if (backend == "accelerate") options.backend = Backend::Accelerate;
            else if (backend == "hybrid") options.backend = Backend::Hybrid;
            else if (backend == "all") options.backend = Backend::All;
            else return false;
        } else if (arg == "--partition" && i + 1 < argc && !partition_given) {
            partition_given = true;
            string value = argv[++i];
            if (value == "rows") options.axis = Axis::Rows;
            else if (value == "columns") options.axis = Axis::Columns;
            else if (value == "k") options.axis = Axis::K;
            else if (value == "auto") options.axis = Axis::Auto;
            else return false;
        } else if (arg == "--cpu-share" && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            options.cpu_share = strtod(value, &end);
            if (end == value || *end || !isfinite(options.cpu_share) ||
                options.cpu_share <= 0 || options.cpu_share >= 1) return false;
        } else if (arg == "--adaptive") {
            options.adaptive = true;
        } else if (arg.rfind("--adaptive-", 0) == 0 && i + 1 < argc) {
            adaptive_parameters = true;
            auto& config = options.balance;
            const char* value = argv[++i];
            if (arg == "--adaptive-window") {
                if (!parse_positive(value, config.window) || config.window < 2 ||
                    config.window > AdaptiveConfig::capacity) return false;
            } else if (arg == "--adaptive-max-interval") {
                if (!parse_positive(value, config.max_interval)) return false;
            } else {
                char* end = nullptr;
                double fraction = strtod(value, &end);
                if (end == value || *end || !isfinite(fraction) || fraction < 0 || fraction > 1)
                    return false;
                if (arg == "--adaptive-threshold") config.threshold = fraction;
                else if (arg == "--adaptive-smoothing" && fraction > 0) config.smoothing = fraction;
                else if (arg == "--adaptive-max-step" && fraction > 0) config.max_step = fraction;
                else return false;
            }
        } else if (arg == "--verbose" || arg == "-v") {
            options.verbose = true;
        } else if (arg == "--auto-tune") {
            options.auto_tune = true;
        } else if (arg == "--diagnose") {
            options.diagnose = true;
        } else if (arg == "--sweep") {
            options.sweep = true;
        } else if (positional < 2 &&
                   parse_positive(argv[i], positional == 0 ? options.n : options.iterations)) {
            ++positional;
        } else {
            return false;
        }
    }

    bool hybrid = options.backend == Backend::Hybrid || options.backend == Backend::All;
    if (adaptive_parameters && !options.adaptive) return false;
    if (options.adaptive && !hybrid) return false;
    if (options.adaptive && !partition_given) options.axis = Axis::Auto;
    int tuning_modes = options.auto_tune + options.sweep + (options.cpu_share > 0);
    if (!hybrid) return !partition_given && !options.diagnose && tuning_modes == 0;
    return options.n >= 2 && tuning_modes <= 1;
}

// Metal's GPU timestamps are host mach time in seconds, as is this clock.
static double now_seconds() {
    static const double tick_seconds = [] {
        mach_timebase_info_data_t info;
        mach_timebase_info(&info);
        return 1e-9 * static_cast<double>(info.numer) / info.denom;
    }();
    return mach_absolute_time() * tick_seconds;
}

struct Matrices {
    int n;
    int stride = 0;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLBuffer> buffer_a = nil;
    id<MTLBuffer> buffer_b = nil;
    id<MTLBuffer> buffer_c = nil;
    vector<float> partial;
    vector<float> host_a, host_b, host_c;
    float* a = nullptr;
    float* b = nullptr;
    float* c = nullptr;

    explicit Matrices(int dimension) : n(dimension) {}

    double gflop() const {
        return 2.0 * n * n * n / 1e9;
    }

    bool initialize(bool use_metal) {
        NSUInteger row_bytes = static_cast<NSUInteger>(n) * sizeof(float);
        if (use_metal) {
            device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                cerr << "Metal is not available on this Mac\n";
                return false;
            }
            queue = [device newCommandQueue];
            if (queue == nil) {
                cerr << "Failed to create a Metal command queue\n";
                return false;
            }
            row_bytes = [MPSMatrixDescriptor rowBytesFromColumns:n dataType:MPSDataTypeFloat32];
            cout << "Metal device: " << device.name.UTF8String << "\n";
        }
        // Align row boundaries so CPU and GPU write separate cache lines.
        row_bytes = (row_bytes + 127) / 128 * 128;
        if (row_bytes / sizeof(float) > INT_MAX ||
            row_bytes > numeric_limits<NSUInteger>::max() / static_cast<NSUInteger>(n)) {
            cerr << "Matrix size is too large\n";
            return false;
        }
        stride = static_cast<int>(row_bytes / sizeof(float));
        NSUInteger matrix_bytes = row_bytes * n;
        if (use_metal) {
            if (matrix_bytes > device.maxBufferLength) {
                cerr << "Each matrix needs " << matrix_bytes
                     << " bytes, but this GPU supports at most " << device.maxBufferLength
                     << " bytes per Metal buffer\n";
                return false;
            }
            buffer_a = [device newBufferWithLength:matrix_bytes options:MTLResourceStorageModeShared];
            buffer_b = [device newBufferWithLength:matrix_bytes options:MTLResourceStorageModeShared];
            buffer_c = [device newBufferWithLength:matrix_bytes options:MTLResourceStorageModeShared];
            if (!buffer_a || !buffer_b || !buffer_c) {
                cerr << "Metal buffer allocation failed (three matrices need about "
                     << 3.0 * matrix_bytes / (1024.0 * 1024.0) << " MiB)\n";
                return false;
            }
            a = static_cast<float*>(buffer_a.contents);
            b = static_cast<float*>(buffer_b.contents);
            c = static_cast<float*>(buffer_c.contents);
        } else {
            host_a.resize(matrix_bytes / sizeof(float));
            host_b.resize(matrix_bytes / sizeof(float));
            host_c.resize(matrix_bytes / sizeof(float));
            a = host_a.data();
            b = host_b.data();
            c = host_c.data();
        }

        mt19937_64 rng(random_device{}());
        uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int row = 0; row < n; ++row) {
            for (int column = 0; column < n; ++column) {
                size_t index = static_cast<size_t>(row) * stride + column;
                a[index] = dist(rng);
                b[index] = dist(rng);
            }
        }
        return true;
    }

    void poison_output(Axis axis) {
        if (axis == Axis::K) fill(partial.begin(), partial.end(), numeric_limits<float>::quiet_NaN());
        fill_n(c, static_cast<size_t>(n) * stride, numeric_limits<float>::quiet_NaN());
    }
};

struct Shape {
    int m, n, k;
};

struct Partition {
    Axis axis;
    int cpu_count, gpu_count;
    Shape cpu, gpu;
    size_t a_offset = 0, b_offset = 0, c_offset = 0;

    // MPS always takes the prefix. SGEMM uses the suffix of the split axis
    // with the original leading dimension, including any row padding.
    Partition(const Matrices& data, int count, Axis direction)
        : axis(direction), cpu_count(count), gpu_count(data.n - count),
          cpu{data.n, data.n, data.n}, gpu(cpu) {
        size_t row_offset = static_cast<size_t>(gpu_count) * data.stride;
        if (axis == Axis::Rows) {
            cpu.m = cpu_count;
            gpu.m = gpu_count;
            a_offset = c_offset = row_offset;
        } else if (axis == Axis::Columns) {
            cpu.n = cpu_count;
            gpu.n = gpu_count;
            b_offset = c_offset = gpu_count;
        } else {
            cpu.k = cpu_count;
            gpu.k = gpu_count;
            a_offset = gpu_count;
            b_offset = row_offset;
        }
    }
};

enum class Slice { Both, Cpu, Gpu };

struct Timing {
    int cpu_count = 0;
    double adaptation = 0;
    double elapsed = 0;
    double cpu = 0;
    double gpu = 0;
    double overlap = 0;
    double reduction = 0;
    double finish_gap = 0;
    bool gpu_timestamps = false;

    double sync_residual() const {
        double covered = cpu + gpu - overlap;
        return max(0.0, elapsed - covered - reduction);
    }

    void record_intervals(double start, double end, double cpu_start, double cpu_end,
                          double gpu_start, double gpu_end) {
        if (!isfinite(gpu_start) || !isfinite(gpu_end) ||
            gpu_start < start || gpu_end <= gpu_start || gpu_end > end) return;
        gpu_timestamps = true;
        gpu = gpu_end - gpu_start;
        if (cpu_end > cpu_start) {
            overlap = max(0.0, min(cpu_end, gpu_end) - max(cpu_start, gpu_start));
            finish_gap = cpu_end - gpu_end;
        }
    }
};

class Multiplication {
    Matrices& matrices;
    Partition split;
    MPSMatrix* matrix_a = nil;
    MPSMatrix* matrix_b = nil;
    MPSMatrix* matrix_c = nil;
    MPSMatrixMultiplication* multiplication = nil;

    void add_partial_product() {
        // Both producers have completed. Add only logical entries.
        const float* partial = matrices.partial.data();
        float* c = matrices.c;
        if (matrices.stride == matrices.n) {
            vDSP_vadd(c, 1, partial, 1, c, 1, matrices.partial.size());
        } else {
            for (int row = 0; row < matrices.n; ++row) {
                size_t offset = static_cast<size_t>(row) * matrices.stride;
                vDSP_vadd(c + offset, 1, partial + offset, 1, c + offset, 1, matrices.n);
            }
        }
    }

public:
    Multiplication(Matrices& data, int count, Axis axis)
        : matrices(data), split(data, count, axis) {
        if (!split.gpu_count) return;
        if (axis == Axis::K)
            data.partial.resize(static_cast<size_t>(data.n) * data.stride);

        NSUInteger row_bytes = static_cast<NSUInteger>(data.stride) * sizeof(float);
        auto matrix = [row_bytes](id<MTLBuffer> buffer, int rows, int columns) {
            MPSMatrixDescriptor* descriptor =
                [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:columns
                                                     rowBytes:row_bytes dataType:MPSDataTypeFloat32];
            return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:descriptor];
        };
        const Shape& gpu = split.gpu;
        matrix_a = matrix(data.buffer_a, gpu.m, gpu.k);
        matrix_b = matrix(data.buffer_b, gpu.k, gpu.n);
        matrix_c = matrix(data.buffer_c, gpu.m, gpu.n);
        multiplication = [[MPSMatrixMultiplication alloc] initWithDevice:data.device
                                                           transposeLeft:NO
                                                          transposeRight:NO
                                                              resultRows:gpu.m
                                                           resultColumns:gpu.n
                                                         interiorColumns:gpu.k
                                                                   alpha:1.0 beta:0.0];
    }

    bool run(Timing& timing, Slice slice = Slice::Both, int repetitions = 1) {
        const bool use_gpu = slice != Slice::Cpu && split.gpu_count;
        const bool use_cpu = slice != Slice::Gpu && split.cpu_count;
        timing = {};
        if (use_gpu && (!multiplication || !matrix_a || !matrix_b || !matrix_c)) {
            cerr << "Failed to initialize MPS matrices or multiplication\n";
            return false;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> command_buffer = nil;
            if (use_gpu) {
                command_buffer = [matrices.queue commandBuffer];
                if (!command_buffer) {
                    cerr << "Failed to create a Metal command buffer\n";
                    return false;
                }
            }
            double start = now_seconds();
            if (use_gpu) {
                [multiplication encodeToCommandBuffer:command_buffer
                                           leftMatrix:matrix_a rightMatrix:matrix_b
                                         resultMatrix:matrix_c];
                [command_buffer commit];
            }

            // Metal runs asynchronously while the calling thread executes SGEMM.
            double cpu_start = 0, cpu_end = 0;
            if (use_cpu) {
                float* output = split.axis == Axis::K ? matrices.partial.data()
                                                      : matrices.c + split.c_offset;
                cpu_start = now_seconds();
                for (int i = 0; i < repetitions; ++i) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                split.cpu.m, split.cpu.n, split.cpu.k, 1.0f,
                                matrices.a + split.a_offset, matrices.stride,
                                matrices.b + split.b_offset, matrices.stride, 0.0f,
                                output, matrices.stride);
                }
                cpu_end = now_seconds();
                timing.cpu = cpu_end - cpu_start;
            }

            if (use_gpu) [command_buffer waitUntilCompleted];
            double end = now_seconds();
            timing.elapsed = end - start;

            if (use_gpu) {
                if (command_buffer.status != MTLCommandBufferStatusCompleted) {
                    const char* message = command_buffer.error.localizedDescription.UTF8String;
                    cerr << "Metal command failed: " << (message ? message : "unknown error") << "\n";
                    return false;
                }
                timing.record_intervals(start, end, cpu_start, cpu_end,
                                        command_buffer.GPUStartTime, command_buffer.GPUEndTime);
            }
            if (split.axis == Axis::K && use_cpu && use_gpu) {
                double reduction_start = now_seconds();
                add_partial_product();
                double complete = now_seconds();
                timing.reduction = complete - reduction_start;
                timing.elapsed = complete - start;
            }
            timing.cpu /= repetitions;
            timing.elapsed /= repetitions;
            return true;
        }
    }
};

// Check all entries for small problems and deterministic samples for large ones.
// Include both sides of each output seam and the matrix edges.
static bool verify(const Matrices& data, int count, Axis axis, bool verbose) {
    int n = data.n;
    int seam = data.n - count;
    set<int> rows = {0, n - 1};
    set<int> columns = {0, n - 1};
    if (axis != Axis::K && seam > 0 && seam < n) {
        auto& indices = axis == Axis::Columns ? columns : rows;
        indices.insert(seam - 1);
        indices.insert(seam);
    }
    int samples = min(n, 16);
    for (int i = 0; i < samples; ++i) {
        rows.insert(static_cast<int>(static_cast<long long>(i) * n / samples));
        columns.insert(static_cast<int>(static_cast<long long>(i) * n / samples));
    }
    if (n <= 32) {
        for (int i = 0; i < n; ++i) {
            rows.insert(i);
            columns.insert(i);
        }
    }
    double max_error = 0;
    for (int row : rows) {
        for (int column : columns) {
            double expected = 0, magnitude = 0;
            for (int k = 0; k < n; ++k) {
                double product = static_cast<double>(data.a[static_cast<size_t>(row) * data.stride + k]) *
                                 data.b[static_cast<size_t>(k) * data.stride + column];
                expected += product;
                magnitude += abs(product);
            }
            double actual = data.c[static_cast<size_t>(row) * data.stride + column];
            double error = abs(actual - expected);
            double tolerance = 1e-5 + 8 * numeric_limits<float>::epsilon() * magnitude;
            if (!isfinite(actual) || error > tolerance) {
                cerr << "Verification failed at (" << row << ", " << column
                     << "): expected " << expected << ", got " << actual
                     << ", tolerance " << tolerance << "\n";
                return false;
            }
            max_error = max(max_error, error);
        }
    }
    if (verbose) {
        cout << "Verification: PASS (" << rows.size() * columns.size()
             << " entries, max absolute error " << max_error << ")\n";
    }
    return true;
}

static double median(vector<double> values) {
    auto middle = values.begin() + values.size() / 2;
    nth_element(values.begin(), middle, values.end());
    // Preserve the existing benchmark's upper-middle median convention.
    return *middle;
}

static double p95(vector<double> values) {
    auto rank = values.end() - values.size() / 20 - 1;
    nth_element(values.begin(), rank, values.end());
    return *rank;
}

struct Result {
    double best_ms = 0;
    double best_gflops = 0;
    double median_ms = 0;
    double median_gflops = 0;
    double sustained_gflops = 0;
    double cpu_active_gflops = 0;
    double gpu_active_gflops = 0;
    double variation = 0;

    Result(const vector<double>& times, double gflop) {
        double best_time = *min_element(times.begin(), times.end());
        double median_time = median(times);
        size_t iterations = times.size();
        double total_time = accumulate(times.begin(), times.end(), 0.0);
        double mean = total_time / iterations;
        double variance = 0;
        for (double time : times) variance += (time - mean) * (time - mean);
        variation = 100 * sqrt(variance / iterations) / mean;
        best_ms = best_time * 1000;
        best_gflops = gflop / best_time;
        median_ms = median_time * 1000;
        median_gflops = gflop / median_time;
        sustained_gflops = gflop * iterations / total_time;
    }

    void print_row(const char* name) const {
        cout << left << setw(13) << name << right << setw(12) << median_ms
             << setw(13) << best_gflops << setw(15) << median_gflops
             << setw(16) << sustained_gflops << setw(11) << variation << "%\n";
    }
};

static bool valid_sample(const Timing& sample) {
    if (sample.elapsed > 0 && isfinite(sample.elapsed)) return true;
    cerr << "Timer resolution insufficient for this sample\n";
    return false;
}

// Only CPU-only products can be shorter than a timer tick. Keep a single
// command buffer and a single SGEMM call for every hybrid sample.
static int calibrate(Multiplication& operation, Slice slice, int minimum = 1) {
    for (int count = minimum; count <= 65536; count *= 2) {
        Timing sample;
        if (!operation.run(sample, slice, count)) return 0;
        if (sample.cpu * count >= 2e-6) return count;
    }
    cerr << "Could not resolve SGEMM duration\n";
    return 0;
}

struct BalanceEvent {
    size_t completed;
    Adjustment change;
};

struct Series {
    Matrices& data;
    int cpu_count;
    Axis axis;
    const char* name;
    // MPS fixes the three dimensions at construction. Cache each visited
    // shape while all entries continue to reference the same matrix buffers.
    map<int, Multiplication> operations;
    Multiplication* operation;
    optional<Balancer> balancer;
    vector<BalanceEvent> events;
    size_t total_iterations = 0;
    bool verbose;
    vector<Timing> samples;
    double loop_seconds = 0;
    int repetitions = 1;

    Series(Matrices& matrices, int count, const char* label, bool details, Axis direction = Axis::Rows)
        : data(matrices), cpu_count(count), axis(direction), name(label),
          operation(&operations.try_emplace(count, matrices, count, direction).first->second),
          verbose(details) {}

    void enable_adaptation(const Options& options) {
        balancer.emplace(options.balance);
        total_iterations = options.iterations;
        samples.reserve(total_iterations);
        // At most one event per check and at least two samples per change.
        size_t checks_bound = 32 + total_iterations / options.balance.max_interval;
        events.reserve(min(total_iterations / 2, checks_bound));
    }

    void rebalance(size_t completed, Timing& timing) {
        double start = now_seconds();
        Adjustment change;
        bool valid = timing.gpu_timestamps && timing.elapsed > 0 && isfinite(timing.elapsed);
        if (balancer->observe(completed, completed < total_iterations,
                              data.n, cpu_count, timing.cpu, valid ? timing.gpu : 0, change)) {
            cpu_count = change.next;
            operation = &operations.try_emplace(cpu_count, data, cpu_count, axis).first->second;
            events.push_back({completed, change});
        }
        timing.adaptation = now_seconds() - start;
    }

    void print_event(const BalanceEvent& event) const {
        const auto& change = event.change;
        double work = data.gflop() / data.n;
        cout << "Rebalance after " << event.completed << ": CPU/GPU " << axis_name(axis)
             << " " << change.previous << "/" << data.n - change.previous
             << " -> " << change.next << "/" << data.n - change.next
             << " | median CPU/GPU " << change.cpu * 1000 << "/" << change.gpu * 1000
             << " ms | imbalance " << change.imbalance * 100 << "% | CPU/GPU "
             << work * change.previous / change.cpu << "/"
             << work * (data.n - change.previous) / change.gpu << " GFLOPS"
             << " | overhead " << 1e6 * samples[event.completed - 1].adaptation << " us\n";
    }

    void print_iteration(size_t i) const {
        const Timing& timing = samples[i];
        double elapsed = timing.elapsed + timing.adaptation;
        cout << "  Iteration " << i + 1 << ": " << elapsed * 1000
             << " ms (" << data.gflop() / elapsed << " GFLOPS)";
        if (balancer) {
            cout << " CPU/GPU " << timing.cpu_count << "/" << data.n - timing.cpu_count;
            if (timing.gpu_timestamps)
                cout << " sync residual " << timing.sync_residual() * 1000 << " ms";
            if (axis == Axis::K) cout << " reduction " << timing.reduction * 1000 << " ms";
        }
        if (timing.cpu > 0 && timing.gpu_timestamps) {
            double percent = 100 * timing.overlap / min(timing.cpu, timing.gpu);
            cout << " [CPU " << timing.cpu * 1000 << " ms, GPU "
                 << timing.gpu * 1000 << " ms, overlap " << percent << "%]";
        }
        cout << "\n" << std::flush;
        if (!events.empty() && events.back().completed == i + 1) {
            print_event(events.back());
            cout << std::flush;
        }
    }

    bool block(int count, int iterations) {
        Timing warmup;
        data.poison_output(axis);
        if (!operation->run(warmup) || !verify(data, cpu_count, axis, verbose)) return false;
        if (samples.empty() && cpu_count == data.n && (data.n <= 32 || warmup.cpu < 0.0001)) {
            repetitions = calibrate(*operation, Slice::Both, data.n <= 8 ? 64 : 1);
            if (!repetitions) return false;
        }

        size_t first = samples.size();
        samples.resize(first + count);
        if (verbose && first == 0) {
            cout << "Products per sample: " << repetitions << "\n";
            cout << "\nBenchmarking (" << iterations << " iterations):\n";
            cout << "========================================\n" << std::flush;
        }
        // An untouched output must fail even when the warm-up succeeded.
        data.poison_output(axis);
        double start = now_seconds();
        for (size_t i = first; i < samples.size(); ++i) {
            if (!operation->run(samples[i], Slice::Both, repetitions)) return false;
            samples[i].cpu_count = cpu_count;
            if (balancer) rebalance(i + 1, samples[i]);
            if (verbose) {
                // Keep logging outside both the product and the measured block.
                loop_seconds += now_seconds() - start;
                if (!valid_sample(samples[i])) return false;
                print_iteration(i);
                start = now_seconds();
            }
        }
        if (!verbose) {
            loop_seconds += now_seconds() - start;
            for (size_t i = first; i < samples.size(); ++i) {
                if (!valid_sample(samples[i])) return false;
            }
        }
        return verify(data, samples.back().cpu_count, axis, verbose);
    }

    bool check_changed_input() {
        // Change a checked output in both slices, including the CPU column suffix.
        auto flip = [&] {
            for (int row = 0; row < data.n; ++row) {
                size_t first = static_cast<size_t>(row) * data.stride;
                data.b[first] *= -1;
                if (axis == Axis::Columns) data.b[first + data.n - 1] *= -1;
            }
        };
        flip();
        data.poison_output(axis);
        Timing check;
        bool ok = operation->run(check) && verify(data, cpu_count, axis, verbose);
        flip();
        return ok;
    }

    void report_balance(const vector<double>& times) const {
        int initial = samples.front().cpu_count;
        int low = initial, high = initial;
        double overhead = 0;
        vector<double> imbalances, synchronization;
        imbalances.reserve(samples.size());
        synchronization.reserve(samples.size());
        for (const Timing& sample : samples) {
            overhead += sample.adaptation;
            if (!sample.gpu_timestamps || sample.cpu <= 0) continue;
            imbalances.push_back(100 * relative_imbalance(sample.cpu, sample.gpu));
            synchronization.push_back(1000 * sample.sync_residual());
        }
        for (const auto& event : events) {
            const auto& change = event.change;
            low = min(low, change.next);
            high = max(high, change.next);
            if (!verbose) print_event(event);
        }
        if (balancer) {
            cout << "Adaptive CPU/GPU " << axis_name(axis) << ": initial "
                 << initial << "/" << data.n - initial << ", final "
                 << cpu_count << "/" << data.n - cpu_count
                 << " | CPU range " << 100.0 * low / data.n << "% to " << 100.0 * high / data.n
                 << "%\nChecks: " << balancer->checks << "   Adjustments: " << events.size()
                 << "   Adaptation overhead: " << overhead * 1000 << " ms ("
                 << 100 * overhead / loop_seconds << "% of loop)\n";
        }
        cout << "P95 latency: " << p95(times) * 1000 << " ms   Loop GFLOPS (end-to-end): "
             << data.gflop() * samples.size() / loop_seconds << "\n";
        if (imbalances.empty()) {
            cout << "Imbalance unavailable (no valid CPU/GPU intervals)\n";
        } else {
            cout << "Imbalance median/P95: " << median(imbalances) << "%/" << p95(imbalances)
                 << "%   Median sync residual: " << median(synchronization) << " ms"
                 << "   Valid intervals: " << imbalances.size() << "/" << samples.size() << "\n";
        }
    }

    Result report() const {
        int iterations = static_cast<int>(samples.size());
        double cpu_share = static_cast<double>(cpu_count) / data.n;
        if (balancer) {
            double assigned = 0;
            for (const auto& sample : samples) assigned += sample.cpu_count;
            cpu_share = assigned / iterations / data.n;
        }
        if (verbose) {
            cout << "\n=== " << name << " ===\n";
            if (balancer) cout << "Mean CPU share: " << 100 * cpu_share << "%\n";
            else cout << "CPU/GPU " << axis_name(axis) << ": " << cpu_count << "/" << data.n - cpu_count
                      << " (" << 100 * cpu_share << "% CPU)\n";
        }
        const double gflop = data.gflop();
        vector<double> times, cpu_times, gpu_times, overlaps, overlap_ms;
        vector<double> concurrent, gaps, uncovered, reductions;
        times.reserve(samples.size());
        for (int i = 0; i < iterations; ++i) {
            const Timing& timing = samples[i];
            double elapsed = timing.elapsed + timing.adaptation;
            times.push_back(elapsed);
            if (axis == Axis::K) reductions.push_back(timing.reduction * 1000);
            // Normalize durations to the mean share for active throughput.
            // Keep raw durations for overlap, gaps and the controller.
            if (verbose && timing.cpu_count > 0)
                cpu_times.push_back(timing.cpu * (cpu_share * data.n / timing.cpu_count));
            if (verbose && timing.gpu_timestamps)
                gpu_times.push_back(timing.gpu * ((1 - cpu_share) * data.n / (data.n - timing.cpu_count)));
            if (cpu_count > 0 && cpu_count < data.n && timing.gpu_timestamps && timing.cpu > 0) {
                double percent = 100 * timing.overlap / min(timing.cpu, timing.gpu);
                overlaps.push_back(percent);
                concurrent.push_back(100 * timing.overlap / elapsed);
                gaps.push_back(timing.finish_gap * 1000);
                if (verbose) {
                    double covered = timing.cpu + timing.gpu - timing.overlap;
                    uncovered.push_back(max(0.0, timing.elapsed - covered) * 1000);
                    overlap_ms.push_back(timing.overlap * 1000);
                }
            }
        }

        Result result(times, gflop);
        if (balancer) result.sustained_gflops = gflop * iterations / loop_seconds;
        if (cpu_count > 0 && cpu_count < data.n) report_balance(times);
        if (!reductions.empty())
            cout << "Median K reduction: " << median(reductions) << " ms\n";
        if (!verbose) {
            if (repetitions > 1) cout << "CPU products per sample: " << repetitions << "\n";
            if (cpu_count > 0 && cpu_count < data.n) {
                if (overlaps.size() == times.size()) {
                    cout << "Overlap: " << median(overlaps) << "%   Concurrent: " << median(concurrent)
                         << "%   Finish gap (CPU - GPU): " << median(gaps) << " ms\n";
                } else {
                    cout << "Execution overlap: unavailable\n";
                }
            }
            return result;
        }

        double worst_time = *max_element(times.begin(), times.end());
        double cpu_time = cpu_times.empty() ? 0 : median(cpu_times);
        double gpu_time = gpu_times.size() == times.size() ? median(gpu_times) : 0;
        if (cpu_time > 0) result.cpu_active_gflops = gflop * cpu_share / cpu_time;
        if (gpu_time > 0) result.gpu_active_gflops = gflop * (1 - cpu_share) / gpu_time;
        cout << "\n=== RESULTS ===\n"
             << "Best time:    " << result.best_ms << " ms\n"
             << "Median time:  " << result.median_ms << " ms\n\n"
             << "Best GFLOPS:   " << result.best_gflops << "\n"
             << "Median GFLOPS: " << result.median_gflops << "\n"
             << "Sustained GFLOPS: " << result.sustained_gflops << "\n"
             << "GFLOPS range: " << gflop / worst_time << " to " << result.best_gflops << "\n"
             << "Time coefficient of variation: " << result.variation << "%\n"
             << "First/last GFLOPS: " << gflop / times.front()
             << " / " << gflop / times.back() << "\n";
        if (loop_seconds > 0)
            cout << "Loop GFLOPS: " << gflop * repetitions * iterations / loop_seconds << "\n";
        if (result.cpu_active_gflops > 0)
            cout << "CPU active GFLOPS: " << result.cpu_active_gflops
                 << (balancer ? " (normalized median " : " (median ") << cpu_time * 1000 << " ms)\n";
        if (result.gpu_active_gflops > 0)
            cout << "GPU active GFLOPS: " << result.gpu_active_gflops
                 << (balancer ? " (normalized median " : " (median ") << gpu_time * 1000 << " ms)\n";
        if (cpu_count > 0 && cpu_count < data.n) {
            if (!balancer) {
                cout << "CPU/GPU contribution to aggregate median GFLOPS: "
                     << result.median_gflops * cpu_share << " / "
                     << result.median_gflops * (1 - cpu_share) << "\n";
            }
            if (overlaps.size() == times.size()) {
                cout << "Median execution overlap: " << median(overlap_ms)
                     << " ms (" << median(overlaps) << "% of shorter backend duration)\n";
                cout << "Median concurrent fraction: " << median(concurrent) << "%\n"
                     << "Median finish gap (CPU minus GPU): " << median(gaps) << " ms\n"
                     << "Median uncovered time: " << median(uncovered) << " ms\n";
            } else {
                cout << "Execution overlap: unavailable (missing or unresolved intervals)\n";
            }
        }
        cout << std::flush;
        return result;
    }
};

static int share_to_count(int n, double share) {
    return clamp(static_cast<int>(lround(n * share)), 1, n - 1);
}

static bool tune(Matrices& data, Axis axis, const Options& options, int& best_count) {
    bool sweep = options.sweep;
    bool verbose = options.verbose;
    if (verbose) cout << "\n=== HYBRID AUTO-TUNING ===\nPartition: " << axis_name(axis) << "\n" << std::flush;
    double start = now_seconds();
    int products = 0;
    struct Candidate {
        int count;
        double elapsed;
        double cpu_elapsed;
        double gpu_elapsed;
    };
    set<int> tried;
    vector<Candidate> candidates;
    auto measure = [&](int count, int samples, bool retest = false) {
        count = clamp(count, 1, data.n - 1);
        if (!retest && !tried.insert(count).second) return true;
        products += samples + 1;
        @autoreleasepool {
            Multiplication multiplication(data, count, axis);
            Timing warmup;
            if (!multiplication.run(warmup)) return false;
            vector<double> times, cpu_times, gpu_times;
            for (int i = 0; i < samples; ++i) {
                Timing timing;
                if (!multiplication.run(timing) || !valid_sample(timing)) return false;
                times.push_back(timing.elapsed);
                cpu_times.push_back(timing.cpu);
                if (timing.gpu_timestamps) gpu_times.push_back(timing.gpu);
            }
            double time = median(times);
            double cpu_time = median(cpu_times);
            double gpu_time = gpu_times.size() == times.size() ? median(gpu_times) : 0;
            if (verbose) {
                cout << "  CPU " << axis_name(axis) << " " << count << " (" << 100.0 * count / data.n
                     << "%): " << time * 1000 << " ms median, CPU "
                     << cpu_time * 1000 << " ms";
                if (gpu_time > 0)
                    cout << ", GPU " << gpu_time * 1000 << " ms";
                cout << "\n" << std::flush;
            }
            candidates.push_back({count, time, cpu_time, gpu_time});
            return true;
        }
    };
    auto rank = [&] {
        sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.elapsed < b.elapsed;
        });
    };

    auto balanced_count = [&](const Candidate& current) {
        if (current.cpu_elapsed <= 0 || current.gpu_elapsed <= 0) return current.count;
        double fraction = balanced_fraction(data.n, current.count, current.cpu_elapsed, current.gpu_elapsed);
        return share_to_count(data.n, fraction);
    };

    if (sweep) {
        for (int percent = 10; percent <= 90; percent += 10) {
            if (!measure(share_to_count(data.n, percent / 100.0), 3)) return false;
        }
        for (double share : {0.05, 0.95}) {
            if (!measure(share_to_count(data.n, share), 3)) return false;
        }
        if (!measure(1, 3) || !measure(data.n - 1, 3)) return false;
        rank();

        // Refine around the coarse winner at finer percentage increments.
        int coarse_best = candidates.front().count;
        for (int delta : {-8, -4, -2, -1, 1, 2, 4, 8}) {
            double share = static_cast<double>(coarse_best) / data.n + delta / 100.0;
            if (!measure(share_to_count(data.n, share), 3)) return false;
        }
        rank();
    } else {
        // Use the same clock and work as the final run. A warm-up precedes
        // each short probe. Only the finalists need repeated measurements.
        for (double share : {0.25, 0.40}) {
            if (!measure(share_to_count(data.n, share), 1)) return false;
        }
        rank();
    }

    const int step = partition_step(data.n);
    const int probes = sweep ? 3 : 1;
    const int passes = sweep ? 4 : 2;
    auto neighbors = [&](int target) {
        int center = static_cast<int>(lround(double(target) / step)) * step;
        return measure(center, probes) && measure(center - step, probes)
            && measure(center + step, probes);
    };
    for (int pass = 0; pass < passes; ++pass) {
        Candidate current = candidates.front();
        if (!neighbors(balanced_count(current))) return false;
        if (sweep && !neighbors(current.count)) return false;
        rank();
        if (candidates.front().count == current.count) break;
    }

    // Recheck the fastest candidates with more samples after the sweep.
    // Reverse their order to reduce the bias of always measuring the winner first.
    size_t finalists_count = min<size_t>(sweep ? 3 : 2, candidates.size());
    vector<Candidate> finalists(candidates.begin(), candidates.begin() + finalists_count);
    candidates.clear();
    int repeats = sweep ? 5 : 3;
    if (verbose) cout << "Retesting fastest splits (" << repeats << " iterations each):\n" << std::flush;
    for (auto candidate = finalists.rbegin(); candidate != finalists.rend(); ++candidate) {
        if (!measure(candidate->count, repeats, true)) return false;
    }
    rank();
    best_count = candidates.front().count;
    if (verbose || options.axis != Axis::Auto) {
        cout << "Tuning: " << tried.size() << " splits, " << products
             << " products, " << now_seconds() - start << " seconds\n";
    }
    if (verbose) {
        cout << "Best measured split: " << best_count << "/" << data.n - best_count
             << " CPU/GPU " << axis_name(axis) << " (" << 100.0 * best_count / data.n << "% CPU)\n" << std::flush;
    }
    return true;
}

static bool diagnose(Matrices& data, Axis axis, int count, int iterations) {
    Multiplication operation(data, count, axis);
    const Slice modes[] = {Slice::Cpu, Slice::Gpu, Slice::Both};
    vector<double> cpu_alone, gpu_alone, cpu_shared, gpu_shared;
    Timing warmup;
    if (!operation.run(warmup)) return false;
    int batch = warmup.cpu < 2e-6 ? calibrate(operation, Slice::Cpu) : 1;
    if (!batch) return false;
    for (int i = 0; i < iterations; ++i) {
        for (int j = 0; j < 3; ++j) {
            Slice mode = modes[(i % 3 + j) % 3];
            Timing sample;
            if (!operation.run(sample, mode, mode == Slice::Cpu ? batch : 1) ||
                !valid_sample(sample)) return false;
            if (mode == Slice::Cpu) cpu_alone.push_back(sample.cpu);
            if (mode == Slice::Gpu) gpu_alone.push_back(sample.gpu);
            if (mode == Slice::Both) {
                cpu_shared.push_back(sample.cpu);
                gpu_shared.push_back(sample.gpu);
            }
        }
    }
    cout << "\n=== MATCHED SLICE DIAGNOSTICS ===\n";
    auto compare = [axis](const char* name, int count, const vector<double>& alone,
                      const vector<double>& shared) {
        cout << name << " (" << count << " " << axis_name(axis) << "): ";
        if (*min_element(alone.begin(), alone.end()) <= 0 ||
            *min_element(shared.begin(), shared.end()) <= 0) {
            cout << "unavailable (unresolved interval)\n";
            return;
        }
        double isolated = median(alone);
        double concurrent = median(shared);
        cout << isolated * 1000 << " ms alone, " << concurrent * 1000
             << " ms concurrent, throughput retained " << 100 * isolated / concurrent << "%\n";
    };
    compare("CPU", count, cpu_alone, cpu_shared);
    compare("GPU", data.n - count, gpu_alone, gpu_shared);
    return true;
}

static bool select_partition(Matrices& data, const Options& options, Axis& axis, int& count) {
    auto choose_count = [&](Axis direction, int& selected) {
        if (options.cpu_share < 0) return tune(data, direction, options, selected);
        selected = share_to_count(data.n, options.cpu_share);
        return true;
    };
    if (options.verbose && options.cpu_share >= 0)
        cout << "\nRequested CPU share: " << options.cpu_share * 100 << "%\n";
    if (axis != Axis::Auto) return choose_count(axis, count);

    // Compare the three finalists under the same conditions after tuning.
    // Rotate their order across rounds and include the full split-K reduction.
    double start = now_seconds();
    struct Finalist {
        Axis axis;
        int count = 0;
        vector<double> times;
        vector<double> reductions;

        explicit Finalist(Axis direction) : axis(direction) {}
    };
    Finalist finalists[] = {Finalist(Axis::Rows), Finalist(Axis::Columns), Finalist(Axis::K)};
    for (auto& candidate : finalists) {
        if (!choose_count(candidate.axis, candidate.count)) return false;
    }
    if (options.verbose) cout << "\n=== PARTITION COMPARISON ===\n" << std::flush;
    for (int round = 0; round < 3; ++round) {
        for (int index = 0; index < 3; ++index) {
            auto& candidate = finalists[(round + index) % 3];
            Multiplication operation(data, candidate.count, candidate.axis);
            Timing warmup;
            data.poison_output(candidate.axis);
            if (!operation.run(warmup)) return false;
            for (int sample = 0; sample < (options.sweep ? 3 : 1); ++sample) {
                Timing timing;
                if (!operation.run(timing) || !valid_sample(timing)) return false;
                candidate.times.push_back(timing.elapsed);
                if (candidate.axis == Axis::K) candidate.reductions.push_back(timing.reduction);
            }
            if (!verify(data, candidate.count, candidate.axis, options.verbose)) return false;
        }
    }
    double fastest = numeric_limits<double>::infinity();
    for (const auto& candidate : finalists) {
        double time = median(candidate.times);
        if (options.verbose) {
            cout << "Partition " << axis_name(candidate.axis) << ", CPU/GPU "
                 << candidate.count << "/" << data.n - candidate.count << ": "
                 << time * 1000 << " ms (" << data.gflop() / time << " GFLOPS)\n";
            if (!candidate.reductions.empty())
                cout << "  Median K reduction: " << median(candidate.reductions) * 1000 << " ms\n";
            cout << std::flush;
        }
        if (time < fastest) {
            fastest = time;
            axis = candidate.axis;
            count = candidate.count;
        }
    }
    cout << "Partition selection including tuning: " << now_seconds() - start << " seconds\n";
    return true;
}

static void print_comparison(const Result& gpu, const Result& cpu, const Result& hybrid, bool verbose) {
    double sum = gpu.median_gflops + cpu.median_gflops;
    double faster = max(gpu.median_gflops, cpu.median_gflops);
    cout << "\nHybrid efficiency: " << 100 * hybrid.median_gflops / sum
         << "%   Speedup over faster backend: " << hybrid.median_gflops / faster << "x\n";
    if (!verbose) return;
    cout << "Isolated median GFLOPS sum: " << sum << "\n";
    if (cpu.cpu_active_gflops > 0 && hybrid.cpu_active_gflops > 0)
        cout << "Hybrid CPU active throughput vs isolated: "
             << 100 * hybrid.cpu_active_gflops / cpu.cpu_active_gflops << "%\n";
    if (gpu.gpu_active_gflops > 0 && hybrid.gpu_active_gflops > 0)
        cout << "Hybrid GPU active throughput vs isolated: "
             << 100 * hybrid.gpu_active_gflops / gpu.gpu_active_gflops << "%\n";
}

int main(int argc, char** argv) {
    @autoreleasepool {
        for (int i = 1; i < argc; ++i) {
            if (string(argv[i]) == "--version") {
                cout << "macbench_fp32 v1.0\n";
                return 0;
            }
            if (string(argv[i]) == "--help" || string(argv[i]) == "-h") {
                usage(argv[0]);
                return 0;
            }
        }
        Options options;
        if (!parse_options(argc, argv, options)) {
            cerr << "Error: invalid benchmark arguments\n";
            usage(argv[0]);
            return 1;
        }
        try {
            Matrices data(options.n);
            if (!data.initialize(options.backend != Backend::Accelerate)) return 1;
            cout << "FP32  " << data.n << " x " << data.n << "   "
                 << options.iterations << " samples per backend\n";
            bool all = options.backend == Backend::All;
            bool hybrid = all || options.backend == Backend::Hybrid;
            Axis axis = options.axis;
            int cpu_count = 0;
            if (hybrid) {
                if (!select_partition(data, options, axis, cpu_count)) return 1;
                cout << "Selected partition: " << axis_name(axis)
                     << "   CPU/GPU: " << cpu_count << "/" << data.n - cpu_count
                     << " (" << 100.0 * cpu_count / data.n << "% CPU)\n";
                if (options.verbose) cout << std::flush;
                if (axis != Axis::K) vector<float>().swap(data.partial);
            }

            vector<Series> series;
            series.reserve(3);
            if (all || options.backend == Backend::Metal)
                series.emplace_back(data, 0, "METAL", options.verbose);
            if (all || options.backend == Backend::Accelerate)
                series.emplace_back(data, data.n, "ACCELERATE", options.verbose);
            if (hybrid) {
                series.emplace_back(data, cpu_count, "HYBRID", options.verbose, axis);
                if (options.adaptive) series.back().enable_adaptation(options);
            }

            int rounds = all ? min(3, options.iterations) : 1;
            for (int round = 0; round < rounds; ++round) {
                int count = options.iterations / rounds + (round < options.iterations % rounds);
                for (size_t i = 0; i < series.size(); ++i) {
                    Series& current = series[(round + i) % series.size()];
                    if (options.verbose) cout << "Round " << round + 1 << ": " << current.name << "\n";
                    if (!current.block(count, options.iterations)) return 1;
                }
            }
            vector<Result> results;
            for (Series& current : series) {
                if (!current.check_changed_input()) return 1;
                results.push_back(current.report());
            }
            cout << "Verification: PASS\n\n"
                 << "Backend        Median ms  Best GFLOPS  Median GFLOPS  Sustained GFLOPS   Time CV\n";
            for (size_t i = 0; i < results.size(); ++i)
                results[i].print_row(series[i].name);
            if (all) print_comparison(results[0], results[1], results[2], options.verbose);
            if (options.verbose) cout << std::flush;
            if (options.diagnose) {
                if (!diagnose(data, axis, series.back().cpu_count, options.iterations)) return 1;
                if (options.verbose) cout << std::flush;
            }
            return 0;
        } catch (const exception& error) {
            cerr << "Benchmark failed: " << error.what() << "\n";
            return 1;
        }
    }
}
