# macbench_fp32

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

The all backend runs the GPU and CPU independently first using the same inputs.
Their median throughputs provide an initial CPU share estimate and the
efficiency baseline. The hybrid backend executes only hybrid multiplications.
The tuner measures a 10% increment sweep, 5% and 95% shares, and the extreme
nonzero shares. It refines the fastest split with steps down to 1% and nearby
64-row-aligned splits for larger matrices. It also estimates a balanced split
from the measured CPU and GPU execution durations, tests nearby aligned
candidates, and recenters the search when a new candidate wins. In all mode it also measures
the initial CPU share estimate. Each candidate has one warm-up and three
timed iterations. The three fastest candidates are rechecked with five
timed iterations each, and the lowest median elapsed time wins. The selected split is
warmed up and measured independently for the requested iteration count.
Tuning times are excluded from final results. For a fixed share, the sweep
is skipped.

### Results and correctness

- Each backend has an untimed warm-up and its own timed iterations.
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
  Verification is outside timed sections and failures return a nonzero exit code.

Three 8192 × 8192 FP32 matrices require about 768 MiB of matrix storage.
The frameworks can allocate additional working memory.

Quick correctness checks:

```bash
./macbench_fp32 17 2 --backend metal
./macbench_fp32 17 2 --backend accelerate
./macbench_fp32 33 2 --backend hybrid --cpu-share 0.25
./macbench_fp32 2 1 --backend hybrid --auto-tune
./macbench_fp32 4096 5 --backend all
```
