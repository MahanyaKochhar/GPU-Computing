# Lab 3: MLP optimization — EEL 5934

**Final kernel:** H5, T=24, C=8. **Median:** 8.7700 ms versus 40.0230 ms for the supplied baseline (**4.56× speedup**).

## Baseline and measurement method

The baseline evaluates three FP32 dense layers for the whole batch: `Y = XWᵀ + bias`. Layers 1–2 apply ReLU; layer 3 returns logits. Each thread computes one output using serial global-memory reads over K. A separate bias/ReLU kernel per layer gives six launches. `experiments/00_naive/student.cu` starts from this algorithm.

- **Environment:** one course L4; CUDA 12.8.1, GCC 12.2.0, `sm_89`, unchanged Makefile flags. CUDA APIs query the actual device, compiled resources and launch limits.
- **Benchmark:** B=4093, dimensions 1000→1990→1010→500, seed=7.
- **Timing:** five runs of 100 full passes; median of printed `per_iter_ms`. CUDA events exclude allocation/transfers. GPU UUID and inputs are fixed throughout this run.
- **Correctness:** CPU reference and sanitizer checks are separate from timing; all reported versions passed required, scalar and tile/coarsening-edge cases.

Commands follow the lab READMEs; the module versions are pinned for reproducibility:

```bash
module load cuda/12.8.1 gcc/12.2.0
make
./mlp 100 37 53 29 10 1
./mlp 257 784 500 300 10 2 --iters 3
compute-sanitizer --tool memcheck --error-exitcode 1 ./mlp 100 37 53 29 10 1
./mlp 4093 1000 1990 1010 500 7 --iters 100
./mlp 4093 1000 1990 1010 500 7 --iters 100 --skip-ref
```

The last command is repeated five times. The submission README lists all required cases and commands for running the saved versions and sweep.

## Cumulative optimization attempts: incremental progression

We progress incrementally: baseline → H1 → H2 → H3 → H4 → H5. Each attempt retains the previous optimizations and adds one new technique; these are cumulative versions, not independent alternatives. Before/after measurements compare consecutive student versions. Parameter tuning follows H5 in the extra-credit section.

Each attempt follows the four optimization steps below. T=16 for H1–H5; C=1 through H3 and C=2 for H4–H5.

### H1: Shared-memory tiling

#### 1. Hypothesis

If a block stages X and W cooperatively, global loads should decrease because its outputs reuse the tiles.

#### 2. Implementation and verification

Added two shared tiles, zero-filled edge loads, and two unconditional barriers per K phase. Weight loads retain their original strided direction. Code: [`student.cu`](experiments/01_tiling/student.cu). Reference and all three sanitizers passed; log prefix: `01_tiling`.

#### 3. Measurements

| Before median | After median | Before/after speedup |
|---:|---:|---:|
| 40.6824 ms | 20.6018 ms | 1.975× |

#### 4. Analysis and next step

Supported. Reuse outweighs the shared-memory/barrier overhead. Next: coalesce weight loads.

### H2: Coalesced weight loads / corner turning

#### 1. Hypothesis

If neighboring threads load adjacent k values in W[out][in], global accesses should coalesce and reduce runtime.

#### 2. Implementation and verification

Loaded each W row contiguously, then read its shared tile in the transposed orientation; other settings stayed fixed. Code: [`student.cu`](experiments/02_corner_turning/student.cu). Reference and all three sanitizers passed; log prefix: `02_corner_turning`.

#### 3. Measurements

| Before median | After median | Before/after speedup |
|---:|---:|---:|
| 20.6018 ms | 26.8338 ms | 0.768× |

#### 4. Analysis and next step

Not supported. Global coalescing alone worsens runtime, consistent with shared-bank conflicts and increased registers. Next: fuse the epilogue.

### H3: Fused bias and ReLU

#### 1. Hypothesis

If the multiply adds bias and applies ReLU before storing, it should eliminate an intermediate memory pass and three launches.

#### 2. Implementation and verification

Moved bias/ReLU into the multiply epilogue; kept the last layer linear and retained intermediate arrays between layers. Code: [`student.cu`](experiments/03_fusion/student.cu). Reference and all three sanitizers passed; log prefix: `03_fusion`.

#### 3. Measurements

| Before median | After median | Before/after speedup |
|---:|---:|---:|
| 26.8338 ms | 26.7914 ms | 1.002× |

#### 4. Analysis and next step

Ranges overlap; the benefit is inconclusive. The matrix multiplies dominate the removed pass. Next: increase work per thread.

### H4: Batch-row coarsening

#### 1. Hypothesis

If a thread computes two batch-row outputs, each staged weight can serve both accumulators and reduce repeated weight traffic.

#### 2. Implementation and verification

Added two private accumulators and two input-row tiles per block while loading each weight tile once. Code: [`student.cu`](experiments/04_coarsening/student.cu). Reference and all three sanitizers passed; log prefix: `04_coarsening`.

#### 3. Measurements

| Before median | After median | Before/after speedup |
|---:|---:|---:|
| 26.7914 ms | 16.9820 ms | 1.578× |

#### 4. Analysis and next step

Supported. Weight reuse outweighs the additional resource cost. Next: change the shared weight stride.

### H5: Padded shared weight tile

#### 1. Hypothesis

If the shared weight row stride changes from T to T+1, column-wise reads should incur fewer bank conflicts.

#### 2. Implementation and verification

Padded only the shared weight tile; kept T=16 and C=2 for the comparison. Code: [`student.cu`](experiments/05_padding/student.cu). Reference and all three sanitizers passed; log prefix: `05_padding`.

#### 3. Measurements

| Before median | After median | Before/after speedup |
|---:|---:|---:|
| 16.9820 ms | 13.4085 ms | 1.267× |

#### 4. Analysis and next step

Supported. Padding changes shared access mapping; register allocation can also change. Next: tune T/C in the sweep.

## Analysis

### Data reuse and bytes per output

For reduction width K, counting FP32 source-level loads/stores:

| Kernel | Approximate bytes/output | Reuse |
|---|---:|---|
| Naive + separate bias pass | `8K + 16` | Repeated global reads |
| Tiled + separate bias pass | `8K/T + 16` | X and W shared across a block |
| Fused, row-coarsened | `4K/T + 4K/(CT) + 8` | X across T columns; W across CT rows |

These are logical traffic estimates, not measured DRAM transactions. For the final configuration:

| Layer | K | Bytes/output | Useful FLOP/byte |
|---|---:|---:|---:|
| 1 | 1000 | 195.50 | 10.23 |
| 2 | 1990 | 381.12 | 10.44 |
| 3 | 1010 | 197.38 | 10.23 |

### Throughput and likely limit

- Matrix work: **36.877 GFLOP/pass**. Final achieved throughput: **4.205 TFLOP/s**, **13.88%** of the published L4 FP32 peak.
- Reference peaks: **30.3 TFLOP/s FP32**, **300 GB/s memory bandwidth** ([NVIDIA L4 specifications](https://www.nvidia.com/en-us/data-center/l4/)). These are cited comparison ceilings; CUDA queries determine launch limits.
- Queried final resources: **88 registers/thread**, **20832 shared bytes/block**, **1 resident blocks/SM estimated**, **37.5% theoretical occupancy**.
- Profiled layers: DRAM utilization **5.76–11.40%**, L2 hit rate **95.60–98.53%**, L1/TEX utilization **73.64–77.47%**, achieved occupancy **37.47–37.51%**.
- Likely limit: on-chip memory/instruction latency and register-limited residency, rather than external DRAM bandwidth. Caching explains why source-level traffic exceeds DRAM traffic. Profiler replay times are excluded from speedups; counters are in `logs/profile.csv`.
- Unsuccessful attempt(s): **02_corner_turning**; explanations are in the corresponding four-part sections.

## Extra credit: sweep of the H5 kernel

**Kernel swept:** `matmul_tiled<T,C>` from `experiments/05_padding/student.cu`—coalesced weights, shared-weight padding, fused bias/ReLU, and batch-row coarsening. Each timing is a full three-layer forward pass; only T and C change.

- **Parameters:** tile width T and batch-row outputs/thread C.
- **Protocol:** 12 supported combinations; five runs × 100 passes per combination, same benchmark/GPU. Every accepted point passed reference and sanitizer checks.

![Final-kernel parameter sweep](sweep.png)

Resource comparison for representative points (all twelve medians are in `summary.csv`):

| T | C | Median ms | Registers/thread | Shared bytes/block | Blocks/SM estimate |
|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 26.5836 | 40 | 544 | 24 |
| 16 | 8 | 9.0318 | 74 | 9280 | 3 |
| 24 | 8 | 8.7547 | 88 | 20832 | 1 |

- **Peak:** T=24, C=8, 8.7547 ms. Slowest tested point: T=8, C=1, 26.5836 ms.
- **Tradeoff:** smaller tiles have less reuse/more phases. Larger/coarser blocks reduce residency. The fastest point has lower occupancy than T=16/C=8, demonstrating that occupancy alone does not predict speed.
- **Rejected points:** T=32/C=8. Queried resource checks rejected these before launch; fallback tiles supplied twelve valid points.
- **Winner verification:** required/edge cases, all three sanitizers, benchmark reference and five repeats passed again. Final-validation and sweep medians are separate measurements.

## Logs: how to read observations and results

| File | What to read |
|---|---|
| `logs/timing.log` | Read `[student] per_iter_ms` in five numbered sections per configuration. `[baseline]` is the supplied driver baseline. |
| `timings.csv` / `summary.csv` | Individual repetitions / five-run medians. `phase` separates attempt, tuning, sweep and final; `speedup` in summary is baseline median ÷ student median. |
| `logs/verification.log` | Require `VERIFY student_vs_ref ... PASS`, zero checked argmax mismatches, `repeat_rel_l2` ≤1e-6, and `RESULT PASS`. Explicit unsupported probes are expected resource rejections. |
| `logs/sanitizer.log` | Memcheck/synccheck: `ERROR SUMMARY: 0 errors`. Racecheck: zero hazards, errors and warnings. |
| `resources.csv` | Queried registers, shared memory, thread limits and occupancy estimates; `unsupported` marks rejected launches. |
| `logs/build.log` / `logs/environment.log` | Actual `make` commands/flags, source hashes, hostname, modules and CUDA version. |
| `logs/profile.csv` | One row per profiled layer; counters support bottleneck analysis and are separate from timing data. |

Example: compare `02_corner_turning` with `01_tiling` in `summary.csv`; their five numbered raw timing sections show the individual observations. Hypothesis speedups compare student versions; final speedup uses the supplied baseline.

Configuration audit: all 100 timed runs matched their printed T/C settings and saved source hashes. 3 preliminary untimed feasibility probes used a stale executable and were excluded. The Slurm script now clean-rebuilds each version and checks the executable settings before accepting results.

Across these checks, the maximum relative L2 error was **8.72e-07**, below **1e-5**; all required class predictions and repeat-consistency checks passed.

## AI assistance and references

OpenAI Codex helped explain the Lab 3 optimization techniques and assisted with implementation after reviewing the course material. CPU-reference checks, sanitizers and the recorded L4 runs verified the result.

Course references: Lab 3 slides 13–21; Module 5 Part 1 slide 30 and Part 2 slides 36–49. [Shared-memory padding reference](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/).
