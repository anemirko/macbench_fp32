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
| `--partition rows\|columns\|k\|auto` | Select the split axis or compare all three. Defaults to rows |
| `--cpu-share F` | Fix the CPU fraction, strictly between 0 and 1 |
| `--auto-tune` | Search for a CPU fraction. This is the default for hybrid and all |
| `--sweep` | Spend more time exploring a wider range of fractions |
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

## Reading the results

- **Throughput** uses 2n³ useful operations per product. Median GFLOPS
  uses the upper-middle elapsed time for an even sample count. Sustained
  GFLOPS divides total work by summed sample times. Time CV is the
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
