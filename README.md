# macbench_fp32

[Refactoring plan and validation protocol](REFACTORING.md)

Build on macOS with Apple Silicon:

```bash
clang++ -O3 -std=c++17 -fobjc-arc bench-metal.mm -o macbench_fp32 \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders \
  -framework Accelerate
```

The executable accepts the original positional arguments (matrix dimension,
default 4096, and timed iterations, default 5), with optional backend flags:

```bash
./macbench_fp32 8192 10                           # original GPU-only mode
./macbench_fp32 8192 10 --backend metal            # GPU/MPS
./macbench_fp32 8192 10 --backend accelerate       # CPU/Accelerate SGEMM
./macbench_fp32 8192 10 --backend hybrid --cpu-share 0.25
./macbench_fp32 8192 10 --backend hybrid --auto-tune
./macbench_fp32 8192 10 --backend all              # all three, auto-tuned
./macbench_fp32 8192 10 --backend all --auto-tune
./macbench_fp32 8192 10 --backend all --cpu-share 0.25
```

Use `--help` to see available options. Hybrid and all default to automatic
tuning. For fixed partitioning, supply a CPU fraction strictly between 0 and 1.
The fraction is rounded to a whole number of output rows, with at least one
row per backend. Hybrid therefore requires a dimension of at least 2.

### Execution and tuning

All three backends calculate the row-major FP32 product C = A × B. Metal uses
MPSMatrixMultiplication, while Accelerate uses `cblas_sgemm` and its
hardware-optimized implementation (which can use AMX on Apple Silicon).
Accelerate controls its internal choice of execution units.

In hybrid mode, the GPU calculates the first group of output rows while
Accelerate calculates the remaining rows on the calling thread. Their input
and output matrices share Metal buffers in unified memory. Each engine writes
its own output rows, with the row stride aligned to 128 bytes. No intermediate
matrix copies or reduction are required. The benchmark waits for both engines
before recording a completed iteration.

The default tuner starts with three hybrid probes. It estimates a balanced
split from simultaneous row rates, then checks progressively smaller
neighborhoods around that estimate. For n ≥ 512 it probes multiples of 64
rows. It tries up to 12 distinct splits, with one warm-up and three samples
per split. Up to two finalists receive one warm-up and five more samples
each. The lowest retest median wins. The full search uses up to 60 products.
Use `--sweep` for the wider percentage and alignment search with up to three
finalists. A fixed share skips both searches.

In all mode, tuning finishes before the reported measurements. Metal,
Accelerate and hybrid rotate through up to three rounds with the requested
total iteration count per backend. Each block gets its own warm-up.
Hybrid-only tuning uses concurrent probes throughout.

### Diagnosing hybrid performance

```bash
./macbench_fp32 8192 10 --backend hybrid --cpu-share 0.1875 --diagnose
./macbench_fp32 8192 10 --backend all --diagnose
./macbench_fp32 8192 10 --backend hybrid --sweep
```

The optional `--diagnose` phase runs after the normal results. Each round
runs the CPU slice alone, the GPU slice alone and both together in rotating
order. The first example compares the same 1536 CPU rows and 6656 GPU rows
with identical inputs, strides and offsets. Retained throughput is isolated
median duration divided by concurrent median duration for each slice.
Tiny CPU-only calls may be batched. The diagnostic rounds are additional
work and use the requested iteration count.

### Results and correctness

- For tiny CPU-only calls, calibration chooses a batch size. The iteration
  count denotes samples. Each sample reports time per product. Unresolved
  wall times stop the benchmark with an error.
- Loop GFLOPS use all products divided by total measured block wall time,
  including command creation and gaps between products. Reporting,
  verification, warm-ups, diagnostics and tuning are outside this interval.
- Best and median GFLOPS use 2n³ floating-point operations divided by elapsed
  wall time. The upper-middle elapsed time is used for even iteration counts,
  preserving the original benchmark convention.
- Hybrid GFLOPS represent the entire completed matrix product, including GPU
  submission and the wait for both engines.
- Sustained GFLOPS are total operations across timed iterations divided by
  their total elapsed time. The reported range, time coefficient of variation
  (standard deviation / mean), and first/last GFLOPS show stability over the
  chosen measurement window. Increase iterations for longer sustained tests.
- In all mode, hybrid efficiency is hybrid median GFLOPS divided by the sum of the two
  independent median GFLOPS results, expressed as a percentage. Speedup is
  relative to the faster isolated backend.
- Execution overlap is the intersection of the SGEMM call interval and Metal's
  GPU execution interval, using host mach time. The percentage is relative to
  the shorter interval. Missing GPU timestamps are reported as unavailable.
- Concurrent fraction divides the overlap by the entire iteration duration.
  Finish gap is CPU end minus GPU end in milliseconds. A negative gap means
  CPU work finished earlier. Uncovered time measures time outside both
  intervals, including scheduling gaps. Each metric is computed per sample
  before taking its median. These intervals describe elapsed time, without
  hardware occupancy counters.
- CPU and GPU active GFLOPS divide each engine's operation count by its own
  median execution duration. Their aggregate contributions instead divide
  the respective operation counts by the median end-to-end wall time, so
  the contributions sum to the measured hybrid GFLOPS. In all mode, the
  active throughput ratios also show how each engine's speed changes during
  concurrent execution. Changes can reflect rectangular GEMM shapes and
  shared system resources.
- Correctness is checked after warm-up and after timed iterations against
  double-precision dot products. All entries are checked for n ≤ 32, with
  sampled rows and columns (including partition boundaries) for larger matrices.
  Each block starts with an invalidated output. A separate final check flips
  the first column of B and restores it afterward.
  Verification is outside timed sections and failures return a nonzero exit code.

Three 8192 × 8192 FP32 matrices require about 768 MiB of matrix storage.
The frameworks can allocate additional working memory.

Run `python3 test_benchmark.py` after building to check the CLI, timing,
partition boundaries and diagnosis on a Metal-capable Mac.

Quick correctness checks:

```bash
./macbench_fp32 17 2 --backend metal
./macbench_fp32 17 2 --backend accelerate
./macbench_fp32 33 2 --backend hybrid --cpu-share 0.25
./macbench_fp32 2 1 --backend hybrid --auto-tune
./macbench_fp32 4096 5 --backend all
```
