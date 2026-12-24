# macbench_fp32

Measure FP32 matrix multiplication on Apple Silicon with Metal Performance
Shaders, Accelerate, or both running concurrently. Each timed product computes
a square **C = A × B**. The hybrid score uses the wall time to finish the
entire product, including any reduction.

## Quick start

On an Apple Silicon Mac with the Xcode Command Line Tools installed, run
these commands from the repository root.

```sh
make
./macbench_fp32 8192 10 --backend all --partition auto
```

This compares Metal, Accelerate and the fastest hybrid configuration found
in this run. For a quick GPU check, run `./macbench_fp32` (4096 × 4096,
five samples). The default report shows one row per backend. Use `-v` for
individual timings, tuning candidates and verification details.

```sh
make test                   # requires Python 3 and a Metal device
./macbench_fp32 --version
make clean                  # remove the local executable
```

## Example measurements

Both v1.0 runs used 8192 × 8192 FP32 matrices, ten timed samples per backend and
automatic partition selection. Values are median GFLOPS except the sustained
column. Each row comes from a single run on that machine.

| Chip | Metal | Accelerate | Hybrid | Hybrid sustained | Partition | CPU share | Speedup |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| M1 Pro | 4008.01 | 1470.22 | 5356.86 | 5334.40 | Columns | 27.34% | 1.34× |
| M4 | 2748.56 | 1708.84 | 3781.75 | 3777.43 | K | 25.00% | 1.38× |

On M1 Pro, selection took 17.08 seconds. The CPU computed 2240 columns
and the GPU computed 5952. The median concurrent fraction was 99.37%.
The CPU finished 0.45 ms earlier than the GPU at the median.
Hybrid efficiency reached 97.78%. To reproduce the selected split, run

```sh
./macbench_fp32 8192 10 --backend hybrid --partition columns --cpu-share 0.2734375
```

An earlier 100-sample M1 Pro run on [69a950c](https://github.com/anemirko/macbench_fp32/commit/69a950c)
sustained 5264.91 GFLOPS with 2176 CPU columns. Its command was

```sh
./macbench_fp32 8192 100 --backend hybrid --partition columns --cpu-share 0.265625
```

## Commands

```sh
./macbench_fp32 [n] [iterations] [options]
```

| Option | Purpose |
| --- | --- |
| `--backend metal` | GPU only, the default |
| `--backend accelerate` | CPU only via `cblas_sgemm`. Accelerate selects the execution units, which may include AMX |
| `--backend hybrid` | One product shared between CPU and GPU |
| `--backend all` | Compare the three backends using the same inputs |
| `--partition rows\|columns\|k\|auto` | Select the split axis or compare all three. Defaults to rows, or auto with `--adaptive` |
| `--cpu-share F` | Set the CPU fraction, strictly between 0 and 1. Adaptive runs use it as the starting value |
| `--auto-tune` | Search for a CPU fraction. This is the default for hybrid and all |
| `--sweep` | Spend more time exploring a wider range of fractions |
| `--adaptive` | Rebalance the selected hybrid partition during timed iterations |
| `--diagnose` | After benchmarking, compare the chosen slices individually and concurrently |
| `--verbose`, `-v` | Print detailed results and timing traces |
| `--help`, `--version` | Show usage or version |

Partitioning, share selection and diagnostics apply to hybrid and all.
Choose at most one of `--cpu-share`, `--auto-tune` and `--sweep`. The CPU
fraction is rounded to an integer along the chosen axis, keeping at least
one element per engine. Hybrid requires n ≥ 2.

## How partitioning works

Metal runs asynchronously while the calling thread executes SGEMM.
Both use the same inputs in shared memory with a padded row stride.

| Axis | Work division | Output |
| --- | --- | --- |
| Rows | Split A by rows and share B | Separate rows of C |
| Columns | Share A and split B by columns | Separate columns of C |
| K | Split A by columns and B by matching rows | Add the two full partial products with Accelerate |

At n = 8192 the three matrices occupy 768 MiB. Split-K and automatic
partition selection require an additional 256 MiB for a partial product.
Frameworks can allocate further working memory.

The quick search starts at 25% and 40% CPU. It estimates a balanced split
from concurrent processing rates and probes nearby sizes twice at most.
For n ≥ 512 the refinement uses multiples of 64. Up to two finalists
receive three timed retests each. Including warm-ups, the search costs
at most 24 products per axis. A fixed share skips this search.

With `--partition auto`, three rounds rotate the order of the axes.
Each round uses one warm-up and one timed product per axis (three timed
products with `--sweep`). The lowest median wall time wins. Split-K timing
includes addition throughout. The reported benchmark runs separately
after selection. For repeated measurements, reuse the printed axis and
CPU share to skip selection.

## Adaptive balancing

```sh
./macbench_fp32 8192 5000 --backend hybrid --partition auto --adaptive -v
./macbench_fp32 8192 500 --backend all --adaptive --adaptive-window 20 --adaptive-max-interval 32
```

Without `--adaptive`, the initial split stays fixed. With it, the normal
tuner selects the axis and starting fraction unless you specify them.
Only the fraction can change after the first timed product. In `all` mode
the controller persists across hybrid blocks. Isolated runs, verification,
warm-up and tuning products never enter the window.

| Option | Default | Range and meaning |
| --- | ---: | --- |
| `--adaptive-threshold` | 0.03 | 0 to 1. Trigger when relative imbalance exceeds this fraction |
| `--adaptive-window` | 50 | 2 to 50 valid samples at the current split |
| `--adaptive-max-interval` | 64 | Positive integer. Maximum spacing between checks |
| `--adaptive-max-step` | 0.05 | Greater than 0 through 1. Maximum change in CPU fraction per update |
| `--adaptive-smoothing` | 0.5 | Greater than 0 through 1. Fraction of the distance to the target |

These options require `--adaptive`. Checks occur after products 2, 4, 8,
16, 32, 64, 128, 192 and so on. For a custom cap the doubling sequence
stops at the cap, then repeats at multiples of the cap. A cap of 5 gives
2, 4, 5, 10, 15. A cap of 1 checks every product. A final scheduled check
counts but cannot change the split after the last product.

For at least two valid pairs, take the separate rolling medians C and G of
SGEMM and GPU execution time. For a CPU assignment of m units out of n,
the controller uses the following calculation on every axis.

```text
imbalance = abs(C - G) / max(C, G)
cpu_rate  = m / C
gpu_rate  = (n - m) / G
target    = cpu_rate / (cpu_rate + gpu_rate)
```

Each unit represents 2n² useful FLOPs. The controller smooths the target,
limits the step and rounds to the nearest permitted split (64-unit grid
for n ≥ 512, single units otherwise). To prevent oscillation, reversing direction raises the threshold by half
the smaller of the threshold and its distance to 1 (3% becomes 4.5%). The split stays unchanged when rounding would overshoot the step
limit or offer no closer legal point. Small matrices can have no legal
move. Invalid GPU timestamps skip a sample. The window resets after a move.

Every change appears in the report with the completed product number,
old and new CPU/GPU counts, pre-change medians, imbalance, estimated
GFLOPS and measured overhead. Verbose mode flushes each iteration, tuning result and change immediately,
including when stdout is redirected. Compact mode lists changes at the end.
The controller reuses shared buffers and caches MPS objects by split.
A new shape may still incur first-use costs. The window can lag sudden
changes, and equal execution times can still yield lower overall throughput
if a different shape slows an engine or split-K reduction dominates.

### Compare fixed and adaptive runs

Use the same axis and exact starting share, power mode and background load.
The example uses the M1 Pro split above. To reproduce the M4 example use
`--partition k --cpu-share 0.25`. Alternate run order across repeated pairs.

```sh
compare_splits() {
    ./macbench_fp32 "$1" "$2" --backend hybrid --partition columns --cpu-share 0.2734375
    ./macbench_fp32 "$1" "$2" --backend hybrid --partition columns --cpu-share 0.2734375 --adaptive
}
compare_splits 8192 500
compare_splits 8192 5000
# Three 16384 × 16384 buffers use 3 GiB, plus 1 GiB for K or auto and framework workspace.
compare_splits 16384 500
```

Compare **Loop GFLOPS (end-to-end)** across modes along with median GFLOPS,
nearest-rank P95 latency, time CV, overlap, concurrent fraction and finish
gap. Median/P95 imbalance summarize valid individual products. The sync
residual is wall time outside the union of both compute intervals and
the K addition. It also includes host submission and scheduling work.
Adaptation overhead times sample ingestion, checks and any MPS setup on
the host. Deferred device work appears in the next product. Event printing
and post-run statistics are outside the measured loop. In verbose mode,
active rates use durations normalized to the mean assigned fraction.
Diagnostics use the final split.

## Reading the results

- **Throughput** uses 2n³ useful operations per product. Median GFLOPS
  uses the upper-middle elapsed time for an even sample count. Sustained
  GFLOPS divides total work by summed sample times for fixed runs. Adaptive
  hybrid runs use full measured loop time for sustained GFLOPS and include
  the controller in sample latencies. Time CV is the
  population standard deviation of durations divided by their mean.
- **Speedup** compares hybrid median throughput with the faster isolated
  backend. **Efficiency** divides it by the sum of both isolated medians.
  In all mode the backends rotate through up to three rounds, preserving
  the requested sample count for each.
- **Overlap** divides the intersection of CPU and GPU intervals by the
  shorter interval. **Concurrent** divides it by the entire product time.
  A negative finish gap means the CPU finished first. Missing GPU timestamps
  make these metrics unavailable.
- **Verbose output** includes active engine rates, loop throughput including
  command creation and inter-product gaps, and time outside both intervals.
  This uncovered time includes split-K addition. Very short CPU calls are
  batched and normalized per product.
- **Diagnostics** compare the same matrix shapes and offsets in isolation
  and together. Retained throughput is isolated duration divided by concurrent
  duration for the same slice, using medians. These extra runs follow the
  main measurements.

Each block has an untimed warm-up and verification against double-precision
dot products. Checks cover every entry for n ≤ 32 and sampled entries
including output boundaries for larger matrices. A final check changes
the input and restores it. Verification failures exit with a nonzero status.
