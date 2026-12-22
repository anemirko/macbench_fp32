# Refactoring plan for macbench_fp32

Baseline commit `3f3cdcd`. Sections 1–4 describe the first implementation and its acceptance criteria.
Section 5 lists follow-up experiments. The current tuner uses hybrid probes
in both modes and retests finalists in reverse rank order. The wider sweep
is available for comparison. M1 Pro validation is pending. Keep project documentation in English.

## Goal and constraints

Reduce time to a verified FP32 product and the cost of finding a good split.
Preserve the executable name, single-source build command, positional arguments,
Metal default, fixed CPU shares, and existing output labels. Keep isolated
benchmarks exclusive to their selected modes and `all`. Any extra diagnostic
work requires an explicit option.

In the detailed M1 Pro run at n = 8192, the CPU handled 1536 rows. Median
SGEMM and GPU durations were 190.863 and 228.771 ms. Overlap covered 99.91%
of the shorter interval, yet the CPU usually finished well before the GPU.
The later 4809 GFLOPS result has no accompanying timing trace. Use the
1536-row split as a reproducible test case and measure the current baseline
again before attributing a change to synchronization.

## 1. Stabilize measurement and verification

- Record baseline output before changing the benchmark. Add regression cases
  for zero-duration samples, missing GPU timestamps and even sample counts.
- For tiny products, calibrate repetitions outside the measured loop until
  the batch spans enough clock ticks. Count completed products, report batch
  size and normalize elapsed time per product. Bound retries and mark
  unresolved rates unavailable. Guard every denominator, including tuning.
- In a separate verification pass, invalidate C before each checked operation
  and vary the inputs to expose stale output. Check both sides of the seam,
  padded rows and edge columns. Keep reference work outside all timers.

**Acceptance.** A 10,000-sample Accelerate run at n = 1 produces finite
rates. A deliberately skipped output write fails verification on a small
matrix. Existing medium and large runs retain one product per timed sample.

## 2. Separate workload description, execution and reporting

- Extract a row partition with explicit CPU and GPU offsets, counts and
  leading dimensions. Reuse it in MPS setup, SGEMM, verification and tuning.
  Keep the matrix owner alive until all submitted commands complete.
- Let the executor return raw timestamps and completion status. Move rate
  calculations and aggregation into pure C++ functions. Buffer iteration
  output until the measured loop finishes.
- Retain the current per-product timer and sustained metric. Add a separate
  loop throughput metric spanning command creation through final completion,
  including inter-iteration gaps. Exclude setup, tuning, verification and I/O.

**Acceptance.** For n = 2, 17, 33 and 513, exercise both extreme legal splits
and a quarter share. Every row has one writer. Compare fixed-share results
against the baseline before changing the search algorithm.

## 3. Measure synchronization and rectangular GEMM costs

Add an opt-in `--diagnose` for hybrid and all. Run the exact selected CPU
slice alone, GPU slice alone and both together on the same inputs, offsets
and strides. Rotate their order across repeated rounds. Keep these samples
separate from the normal benchmark. Compare each slice with its isolated
counterpart to quantify the change during concurrent execution.

For each product record wall time W, CPU call duration C, GPU command
duration G and interval intersection I on the same clock. Compute each
quantity per iteration before summarizing it.

| Metric | Calculation | Interpretation |
| --- | --- | --- |
| Existing overlap | I / min(C, G) | Fraction of the shorter interval covered |
| Concurrent fraction | I / W | Fraction of wall time with both intervals active |
| CPU-only and GPU-only time | C − I and G − I | Time with just one interval active |
| Uncovered time | W − (C + G − I) | Time outside both measured intervals |
| Finish gap | CPU end − GPU end | Negative when the CPU finishes first |

Uncovered time includes host work and scheduling gaps. Report missing or
inconsistent timestamps explicitly. For batches, retain individual intervals
or mark per-product overlap unavailable.

**Acceptance.** Synthetic nested, disjoint and partially overlapping
intervals recover the expected fractions. A 190 ms CPU interval inside a
230 ms GPU interval covering the full iteration gives 100% overlap and
82.6% concurrent time. Diagnostic output identifies the exact slice sizes.

## 4. Shorten tuning and control measurement order

- Seed the search with concurrent row rates from a hybrid probe. In all
  mode, allow a short isolated calibration before tuning. Separate calibration
  from the final comparison.
- Probe the predicted balance and adjacent aligned splits. Keep an unaligned
  candidate, deduplicate rounded splits and use wall time to rank them.
  Retest finalists in alternating order. Fall back to a small wall-time
  search when GPU timestamps are missing.
- Start with a budget of 12 distinct candidates and 60 products including
  warm-ups and retests. Report tuning seconds, product count and winner.
  Fixed shares bypass tuning.
- In all mode, rotate backend order across measurement blocks after tuning.
  Preserve the requested total sample count per backend. Warm up outside
  each block and sum only that backend's block durations for loop throughput.

**Acceptance.** On the same device, compare the new search against the
baseline sweep in five paired runs. Proposed targets are at least 50% less
median tuning time and at most 2% loss in median hybrid throughput. Report
variation and repeat inconclusive comparisons. Keep the previous search
available during evaluation.

## 5. Choose experiments from the diagnostic results

| Observation | First experiment | Cost to include |
| --- | --- | --- |
| Persistent finish gap | Adjust the next iteration's split by a bounded step | Reconfiguration and scheduling |
| Slow isolated rectangular slice | Compare row and column partitions | Layout changes and copying |
| Both slices slow down together | Compare Accelerate threading settings | Full end-to-end execution |
| Large gaps between products | Queue two independent outputs | Buffer ownership, queue fill and drain |

Evaluate dynamic row blocks and split-K only after simpler experiments.
Count reduction time and extra memory for split-K. Use 2n³ useful operations
per completed product across all strategies. Report pipelined throughput
separately from single-product latency. Promote a strategy only after
repeatable gains and successful verification.

## Validation protocol

Build both revisions with the README command and identical compiler flags.
Record chip, macOS, power mode, matrix size, sample count and chosen split.
Alternate revision order on the same Mac. Use M1 Pro as the primary target
and M4 as a cross-check. Compare results within each device.

```bash
./macbench_fp32 1 10000 --backend accelerate
./macbench_fp32 17 2
./macbench_fp32 17 2 --backend metal
./macbench_fp32 2 1 --backend hybrid --auto-tune
./macbench_fp32 33 2 --backend hybrid --cpu-share 0.25
./macbench_fp32 8192 10 --backend hybrid --cpu-share 0.1875
./macbench_fp32 8192 10 --backend all
```

For each performance comparison record median and sustained GFLOPS, loop
throughput, time variation, finish gap, concurrent fraction and tuning cost
where available. Keep raw samples with the comparison so a single slow
iteration can be traced to its CPU, GPU and wall intervals.
