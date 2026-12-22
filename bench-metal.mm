#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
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

struct Options {
    int n = 4096;
    int iterations = 5;
    Backend backend = Backend::Metal;
    double cpu_share = -1.0;
    bool auto_tune = false;
    bool diagnose = false;
    bool sweep = false;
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
    cout << "Usage: " << program << " [n] [iterations]"
         << " [--backend metal|accelerate|hybrid|all]"
         << " [--cpu-share 0..1 | --auto-tune | --sweep] [--diagnose]\n"
         << "Defaults: n=4096, iterations=5, backend=metal.\n"
         << "Hybrid and all automatically tune unless --cpu-share is supplied"
         << " (strictly between 0 and 1).\n";
}

static bool parse_options(int argc, char** argv, Options& options) {
    int positional = 0;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--backend" && i + 1 < argc) {
            string backend = argv[++i];
            if (backend == "metal") options.backend = Backend::Metal;
            else if (backend == "accelerate") options.backend = Backend::Accelerate;
            else if (backend == "hybrid") options.backend = Backend::Hybrid;
            else if (backend == "all") options.backend = Backend::All;
            else return false;
        } else if (arg == "--cpu-share" && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            options.cpu_share = strtod(value, &end);
            if (end == value || *end || !isfinite(options.cpu_share) ||
                options.cpu_share <= 0 || options.cpu_share >= 1) return false;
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
    if (!hybrid)
        return !options.auto_tune && !options.sweep && !options.diagnose && options.cpu_share < 0;
    return options.n >= 2 && (options.auto_tune + options.sweep + (options.cpu_share > 0) <= 1);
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
    vector<float> host_a, host_b, host_c;
    float* a = nullptr;
    float* b = nullptr;
    float* c = nullptr;

    explicit Matrices(int dimension) : n(dimension) {}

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

    void poison_output() {
        fill_n(c, static_cast<size_t>(n) * stride, numeric_limits<float>::quiet_NaN());
    }
};

struct Partition {
    int gpu_rows;
    int cpu_rows;
    size_t cpu_offset;

    Partition(const Matrices& data, int rows)
        : gpu_rows(data.n - rows), cpu_rows(rows),
          cpu_offset(static_cast<size_t>(gpu_rows) * data.stride) {}
};

enum class Slice { Both, Cpu, Gpu };

struct Timing {
    double elapsed = 0;
    double cpu = 0;
    double gpu = 0;
    double overlap = 0;
    double finish_gap = 0;
    bool gpu_timestamps = false;

    void record_intervals(double start, double end, double cpu_start, double cpu_end,
                          double gpu_start, double gpu_end) {
        if (!isfinite(gpu_start) || !isfinite(gpu_end) || gpu_start < start || gpu_end <= gpu_start || gpu_end > end) return;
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

public:
    Multiplication(Matrices& data, int rows)
        : matrices(data), split(data, rows) {
        int gpu_rows = split.gpu_rows;
        if (gpu_rows == 0) return;
        NSUInteger row_bytes = static_cast<NSUInteger>(data.stride) * sizeof(float);
        MPSMatrixDescriptor* partial =
            [MPSMatrixDescriptor matrixDescriptorWithRows:gpu_rows columns:data.n
                                                 rowBytes:row_bytes dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* full =
            [MPSMatrixDescriptor matrixDescriptorWithRows:data.n columns:data.n
                                                 rowBytes:row_bytes dataType:MPSDataTypeFloat32];
        matrix_a = [[MPSMatrix alloc] initWithBuffer:data.buffer_a descriptor:partial];
        matrix_b = [[MPSMatrix alloc] initWithBuffer:data.buffer_b descriptor:full];
        matrix_c = [[MPSMatrix alloc] initWithBuffer:data.buffer_c descriptor:partial];
        multiplication = [[MPSMatrixMultiplication alloc] initWithDevice:data.device
                                                           transposeLeft:NO
                                                          transposeRight:NO
                                                              resultRows:gpu_rows
                                                           resultColumns:data.n
                                                         interiorColumns:data.n
                                                                   alpha:1.0 beta:0.0];
    }

    bool run(Timing& timing, Slice slice = Slice::Both, int repetitions = 1) {
        const int gpu_rows = slice == Slice::Cpu ? 0 : split.gpu_rows;
        const int cpu_rows = slice == Slice::Gpu ? 0 : split.cpu_rows;
        timing = {};
        if (gpu_rows && (!multiplication || !matrix_a || !matrix_b || !matrix_c)) {
            cerr << "Failed to initialize MPS matrices or multiplication\n";
            return false;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> command_buffer = nil;
            if (gpu_rows) {
                command_buffer = [matrices.queue commandBuffer];
                if (!command_buffer) {
                    cerr << "Failed to create a Metal command buffer\n";
                    return false;
                }
            }
            double start = now_seconds();
            if (gpu_rows) {
                [multiplication encodeToCommandBuffer:command_buffer
                                           leftMatrix:matrix_a rightMatrix:matrix_b
                                         resultMatrix:matrix_c];
                [command_buffer commit];
            }

            // Metal runs asynchronously while the calling thread executes SGEMM.
            double cpu_start = 0, cpu_end = 0;
            if (cpu_rows) {
                size_t offset = split.cpu_offset;
                cpu_start = now_seconds();
                for (int i = 0; i < repetitions; ++i) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                cpu_rows, matrices.n, matrices.n, 1.0f,
                                matrices.a + offset, matrices.stride,
                                matrices.b, matrices.stride, 0.0f,
                                matrices.c + offset, matrices.stride);
                }
                cpu_end = now_seconds();
                timing.cpu = cpu_end - cpu_start;
            }

            if (gpu_rows) [command_buffer waitUntilCompleted];
            double end = now_seconds();
            timing.elapsed = end - start;

            if (gpu_rows) {
                if (command_buffer.status != MTLCommandBufferStatusCompleted) {
                    cerr << "Metal command failed: "
                         << (command_buffer.error.localizedDescription.UTF8String ?: "unknown error")
                         << "\n";
                    return false;
                }
                timing.record_intervals(start, end, cpu_start, cpu_end,
                                        command_buffer.GPUStartTime, command_buffer.GPUEndTime);
            }
            timing.cpu /= repetitions;
            timing.elapsed /= repetitions;
            return true;
        }
    }
};

// Check all entries for small problems and deterministic samples for large ones.
// Include rows on both sides of the partition seam and the matrix edges.
static bool verify(const Matrices& data, int cpu_rows) {
    int n = data.n;
    int seam = Partition(data, cpu_rows).gpu_rows;
    set<int> rows = {0, n - 1};
    set<int> columns = {0, n - 1};
    if (seam > 0 && seam < n) {
        rows.insert(seam - 1);
        rows.insert(seam);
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
    cout << "Verification: PASS (" << rows.size() * columns.size()
         << " entries, max absolute error " << max_error << ")\n";
    return true;
}

static double median(vector<double> values) {
    sort(values.begin(), values.end());
    // Preserve the existing benchmark's upper-middle median convention.
    return values[values.size() / 2];
}

struct Result {
    double median_gflops = 0;
    double sustained_gflops = 0;
    double cpu_active_gflops = 0;
    double gpu_active_gflops = 0;
    double cpu_share = 0;
    double variation = 0;
    double overlap_percent = 0;
    bool overlap_available = false;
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

struct Series {
    Matrices& data;
    int cpu_rows;
    const char* name;
    Multiplication operation;
    vector<Timing> samples;
    double loop_seconds = 0;
    int repetitions = 1;

    Series(Matrices& matrices, int rows, const char* label)
        : data(matrices), cpu_rows(rows), name(label), operation(data, rows) {}

    bool block(int count) {
        Timing warmup;
        data.poison_output();
        if (!operation.run(warmup) || !verify(data, cpu_rows)) return false;
        if (samples.empty() && cpu_rows == data.n && (data.n <= 32 || warmup.cpu < 0.0001)) {
            repetitions = calibrate(operation, Slice::Both, data.n <= 8 ? 64 : 1);
            if (!repetitions) return false;
        }

        size_t first = samples.size();
        samples.resize(first + count);
        // An untouched output must fail even when the warm-up succeeded.
        data.poison_output();
        double start = now_seconds();
        for (size_t i = first; i < samples.size(); ++i) {
            if (!operation.run(samples[i], Slice::Both, repetitions)) return false;
        }
        loop_seconds += now_seconds() - start;
        for (size_t i = first; i < samples.size(); ++i) {
            if (!valid_sample(samples[i])) return false;
        }
        return verify(data, cpu_rows);
    }

    bool check_changed_input() {
        // Negating B's first column changes a checked output in every row.
        auto flip = [&] {
            for (int row = 0; row < data.n; ++row)
                data.b[static_cast<size_t>(row) * data.stride] *= -1;
        };
        flip();
        data.poison_output();
        Timing check;
        bool ok = operation.run(check) && verify(data, cpu_rows);
        flip();
        return ok;
    }

    Result report() const {
        Result result;
        int iterations = static_cast<int>(samples.size());
        cout << "\n=== " << name << " ===\n";
        result.cpu_share = static_cast<double>(cpu_rows) / data.n;
        cout << "CPU/GPU rows: " << cpu_rows << "/" << data.n - cpu_rows
             << " (" << 100 * result.cpu_share << "% CPU)\n";
        cout << "Products per sample: " << repetitions << "\n";
        vector<double> times, cpu_times, gpu_times, overlaps, overlap_ms;
        vector<double> concurrent, gaps, uncovered;
        const double gflop = 2.0 * data.n * data.n * data.n / 1e9;
        cout << "\nBenchmarking (" << iterations << " iterations):\n";
        cout << "========================================\n";
        for (int i = 0; i < iterations; ++i) {
            const Timing& timing = samples[i];
            times.push_back(timing.elapsed);
            if (cpu_rows > 0) cpu_times.push_back(timing.cpu);
            if (timing.gpu_timestamps) gpu_times.push_back(timing.gpu);
            cout << "  Iteration " << i + 1 << ": " << timing.elapsed * 1000
                 << " ms (" << gflop / timing.elapsed << " GFLOPS)";
            if (cpu_rows > 0 && cpu_rows < data.n && timing.gpu_timestamps && timing.cpu > 0) {
                double percent = 100 * timing.overlap / min(timing.cpu, timing.gpu);
                overlaps.push_back(percent);
                concurrent.push_back(100 * timing.overlap / timing.elapsed);
                gaps.push_back(timing.finish_gap * 1000);
                uncovered.push_back(max(0.0, timing.elapsed - timing.cpu - timing.gpu + timing.overlap) * 1000);
                overlap_ms.push_back(timing.overlap * 1000);
                cout << " [CPU " << timing.cpu * 1000 << " ms, GPU "
                     << timing.gpu * 1000 << " ms, overlap " << percent << "%]";
            }
            cout << "\n";
        }

        double best_time = *min_element(times.begin(), times.end());
        double worst_time = *max_element(times.begin(), times.end());
        double median_time = median(times);
        double total_time = accumulate(times.begin(), times.end(), 0.0);
        double mean = total_time / iterations;
        double variance = 0;
        for (double time : times) variance += (time - mean) * (time - mean);
        result.variation = 100 * sqrt(variance / iterations) / mean;
        result.median_gflops = gflop / median_time;
        result.sustained_gflops = gflop * iterations / total_time;
        if (!cpu_times.empty() && median(cpu_times) > 0)
            result.cpu_active_gflops = gflop * result.cpu_share / median(cpu_times);
        if (gpu_times.size() == times.size())
            result.gpu_active_gflops = gflop * (1 - result.cpu_share) / median(gpu_times);

        cout << "\n=== RESULTS ===\n"
             << "Best time:    " << best_time * 1000 << " ms\n"
             << "Median time:  " << median_time * 1000 << " ms\n\n"
             << "Best GFLOPS:   " << gflop / best_time << "\n"
             << "Median GFLOPS: " << result.median_gflops << "\n"
             << "Sustained GFLOPS: " << result.sustained_gflops << "\n"
             << "GFLOPS range: " << gflop / worst_time << " to " << gflop / best_time << "\n"
             << "Time coefficient of variation: " << result.variation << "%\n"
             << "First/last GFLOPS: " << gflop / times.front()
             << " / " << gflop / times.back() << "\n";
        if (loop_seconds > 0)
            cout << "Loop GFLOPS: " << gflop * repetitions * iterations / loop_seconds << "\n";
        if (result.cpu_active_gflops > 0)
            cout << "CPU active GFLOPS: " << result.cpu_active_gflops
                 << " (median " << median(cpu_times) * 1000 << " ms)\n";
        if (result.gpu_active_gflops > 0)
            cout << "GPU active GFLOPS: " << result.gpu_active_gflops
                 << " (median " << median(gpu_times) * 1000 << " ms)\n";
        if (cpu_rows > 0 && cpu_rows < data.n) {
            cout << "CPU/GPU contribution to aggregate median GFLOPS: "
                 << result.median_gflops * result.cpu_share << " / "
                 << result.median_gflops * (1 - result.cpu_share) << "\n";
            result.overlap_available = overlaps.size() == times.size();
            if (result.overlap_available) {
                result.overlap_percent = median(overlaps);
                cout << "Median execution overlap: " << median(overlap_ms)
                     << " ms (" << result.overlap_percent << "% of shorter backend duration)\n";
                cout << "Median concurrent fraction: " << median(concurrent) << "%\n"
                     << "Median finish gap (CPU minus GPU): " << median(gaps) << " ms\n"
                     << "Median uncovered time: " << median(uncovered) << " ms\n";
            } else {
                cout << "Execution overlap: unavailable (missing or unresolved intervals)\n";
            }
        }
        return result;
    }
};

static int share_to_rows(int n, double share) {
    return clamp(static_cast<int>(lround(n * share)), 1, n - 1);
}

static bool tune(Matrices& data, bool sweep, int& best_rows) {
    cout << "\n=== HYBRID AUTO-TUNING ===\n";
    double start = now_seconds();
    int products = 0;
    struct Candidate {
        int rows;
        double elapsed;
        double cpu_elapsed;
        double gpu_elapsed;
    };
    set<int> tried;
    vector<Candidate> candidates;
    auto measure = [&](int rows, int samples, bool retest = false) {
        rows = clamp(rows, 1, data.n - 1);
        if (!sweep && !retest && tried.size() >= 12) return true;
        if (!retest && !tried.insert(rows).second) return true;
        products += samples + 1;
        @autoreleasepool {
            Multiplication multiplication(data, rows);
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
            cout << "  CPU rows " << rows << " (" << 100.0 * rows / data.n
                 << "%): " << time * 1000 << " ms median, CPU "
                 << cpu_time * 1000 << " ms";
            if (gpu_time > 0)
                cout << ", GPU " << gpu_time * 1000 << " ms";
            cout << "\n";
            candidates.push_back({rows, time, cpu_time, gpu_time});
            return true;
        }
    };
    auto rank = [&] {
        sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.elapsed < b.elapsed;
        });
    };

    auto balanced_rows = [&](const Candidate& current) {
        if (current.cpu_elapsed <= 0 || current.gpu_elapsed <= 0) return current.rows;
        double cpu_rate = current.rows / current.cpu_elapsed;
        double gpu_rate = (data.n - current.rows) / current.gpu_elapsed;
        return share_to_rows(data.n, cpu_rate / (cpu_rate + gpu_rate));
    };

    if (sweep) {
        for (int percent = 10; percent <= 90; percent += 10) {
            if (!measure(share_to_rows(data.n, percent / 100.0), 3)) return false;
        }
        for (double share : {0.05, 0.95}) {
            if (!measure(share_to_rows(data.n, share), 3)) return false;
        }
        if (!measure(1, 3) || !measure(data.n - 1, 3)) return false;
        rank();

        // Refine around the coarse winner at finer percentage increments.
        int coarse_best = candidates.front().rows;
        for (int delta : {-8, -4, -2, -1, 1, 2, 4, 8}) {
            double share = static_cast<double>(coarse_best) / data.n + delta / 100.0;
            if (!measure(share_to_rows(data.n, share), 3)) return false;
        }
        rank();

        // Rectangular GEMMs may benefit from complete row tiles. Search around
        // both the measured winner and the split predicted to balance its two
        // execution durations. Recenter when a boundary candidate wins.
        if (data.n >= 512) {
            auto probe_aligned = [&](int rows) {
                int aligned = static_cast<int>(lround(rows / 64.0)) * 64;
                for (int delta : {-64, 0, 64}) {
                    if (!measure(aligned + delta, 3)) return false;
                }
                return true;
            };
            cout << "Refining aligned and balanced splits:\n";
            for (int pass = 0; pass < 4; ++pass) {
                Candidate current = candidates.front();
                if (!probe_aligned(current.rows)) return false;
                if (current.cpu_elapsed > 0 && current.gpu_elapsed > 0) {
                    int balanced = balanced_rows(current);
                    cout << "  Duration-balanced estimate: " << balanced << " CPU rows ("
                         << 100.0 * balanced / data.n << "%)\n";
                    if (!probe_aligned(balanced)) return false;
                }
                rank();
                if (candidates.front().rows == current.rows) break;
            }
        }
        rank();
    } else {
        // Start with concurrent measurements. Keep the search bounded even
        // when the fastest candidate changes on every pass.
        for (double share : {0.2, 0.4, 0.6}) {
            if (!measure(share_to_rows(data.n, share), 3)) return false;
        }
        rank();
        int step = data.n >= 512 ? 64 : 1;
        for (int pass = 0; pass < 3; ++pass) {
            Candidate current = candidates.front();
            int target = balanced_rows(current);
            int center = static_cast<int>(lround(double(target) / step)) * step;
            int radius = max(step, data.n / (16 << pass) / step * step);
            if (!measure(center, 3) || !measure(center - radius, 3) ||
                !measure(center + radius, 3)) return false;
            rank();
        }
    }

    // Recheck the fastest candidates with more samples after the sweep.
    // Reverse their order to reduce the bias of always measuring the winner first.
    vector<Candidate> finalists(candidates.begin(), candidates.begin() + min<size_t>(sweep ? 3 : 2, candidates.size()));
    candidates.clear();
    cout << "Retesting fastest splits (5 iterations each):\n";
    for (auto candidate = finalists.rbegin(); candidate != finalists.rend(); ++candidate) {
        if (!measure(candidate->rows, 5, true)) return false;
    }
    rank();
    best_rows = candidates.front().rows;
    cout << "Tuning: " << tried.size() << " splits, " << products
         << " products, " << now_seconds() - start << " seconds\n";
    cout << "Best measured split: " << best_rows << "/" << data.n - best_rows
         << " CPU/GPU rows (" << 100.0 * best_rows / data.n << "% CPU)\n";
    return true;
}

static bool diagnose(Matrices& data, int rows, int iterations) {
    Multiplication operation(data, rows);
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
    auto compare = [](const char* name, int count, const vector<double>& alone,
                      const vector<double>& shared) {
        cout << name << " (" << count << " rows): ";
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
    compare("CPU", rows, cpu_alone, cpu_shared);
    compare("GPU", data.n - rows, gpu_alone, gpu_shared);
    return true;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        for (int i = 1; i < argc; ++i) {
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
            cout << "Matrix dimension: n = " << options.n << " (FP32)\n";

            if (options.backend == Backend::Metal || options.backend == Backend::Accelerate) {
                bool metal = options.backend == Backend::Metal;
                Series single(data, metal ? 0 : data.n, metal ? "METAL" : "ACCELERATE");
                if (!single.block(options.iterations) || !single.check_changed_input()) return 1;
                single.report();
                return 0;
            }

            int cpu_rows = 0;
            if (options.cpu_share >= 0) {
                cpu_rows = share_to_rows(data.n, options.cpu_share);
                cout << "\nRequested CPU share: " << options.cpu_share * 100 << "%\n";
            } else if (!tune(data, options.sweep, cpu_rows)) {
                return 1;
            }

            Series joint(data, cpu_rows, "HYBRID");
            if (options.backend == Backend::Hybrid) {
                if (!joint.block(options.iterations) || !joint.check_changed_input()) return 1;
                joint.report();
                if (options.diagnose && !diagnose(data, cpu_rows, options.iterations)) return 1;
                return 0;
            }

            Series metal(data, 0, "METAL");
            Series accelerate(data, data.n, "ACCELERATE");
            Series* order[] = {&metal, &accelerate, &joint};
            int rounds = min(3, options.iterations);
            for (int round = 0; round < rounds; ++round) {
                int count = options.iterations / rounds + (round < options.iterations % rounds);
                for (int index = 0; index < 3; ++index) {
                    Series& series = *order[(round + index) % 3];
                    cout << "Round " << round + 1 << ": " << series.name << "\n";
                    if (!series.block(count)) return 1;
                }
            }
            for (Series* series : order) {
                if (!series->check_changed_input()) return 1;
            }
            Result gpu = metal.report();
            Result cpu = accelerate.report();
            Result hybrid = joint.report();
            double ideal_sum = gpu.median_gflops + cpu.median_gflops;
            cout << "\n=== COMPARISON ===\n"
                 << "Backend       Median GFLOPS    Sustained GFLOPS\n"
                 << "Metal         " << gpu.median_gflops << "    " << gpu.sustained_gflops << "\n"
                 << "Accelerate    " << cpu.median_gflops << "    " << cpu.sustained_gflops << "\n"
                 << "Hybrid        " << hybrid.median_gflops << "    " << hybrid.sustained_gflops << "\n"
                 << "Hybrid CPU/GPU workload: " << hybrid.cpu_share * 100
                 << "% / " << (1 - hybrid.cpu_share) * 100 << "%\n"
                 << "Isolated median GFLOPS sum: " << ideal_sum << "\n"
                 << "Hybrid efficiency: " << 100 * hybrid.median_gflops / ideal_sum << "%\n"
                 << "Hybrid speedup over fastest isolated backend: "
                 << hybrid.median_gflops / max(gpu.median_gflops, cpu.median_gflops) << "x\n";
            if (cpu.cpu_active_gflops > 0 && hybrid.cpu_active_gflops > 0)
                cout << "Hybrid CPU active throughput vs isolated: "
                     << 100 * hybrid.cpu_active_gflops / cpu.cpu_active_gflops << "%\n";
            if (gpu.gpu_active_gflops > 0 && hybrid.gpu_active_gflops > 0)
                cout << "Hybrid GPU active throughput vs isolated: "
                     << 100 * hybrid.gpu_active_gflops / gpu.gpu_active_gflops << "%\n";
            if (options.diagnose && !diagnose(data, cpu_rows, options.iterations)) return 1;
            return 0;
        } catch (const exception& error) {
            cerr << "Benchmark failed: " << error.what() << "\n";
            return 1;
        }
    }
}
