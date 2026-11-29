# Lab 3 MLP: build and run

This folder contains the complete MLP project and the submission evidence.
`src/student.cu` is the **final tuned H5 implementation**, combining shared-memory
tiling, coalesced weight loading, bias/ReLU fusion, batch-row coarsening, and
shared-weight padding. The extra-credit sweep selected **T=24, C=8** for this
file. All other supplied source, header, Makefile and input-size files are unchanged.

## Build and check the final kernel

Run GPU commands inside a course L4 allocation. The assignment's
`module load cuda gcc` is pinned below to the tested versions; compiler flags
remain those in the supplied Makefile.

```bash
module load cuda/12.8.1 gcc/12.2.0
make
./mlp 100 37 53 29 10 1
./mlp 257 784 500 300 10 2
./mlp 1000 100 70 40 10 3
./mlp 33 17 19 23 5 4
./mlp 64 64 64 64 64 5
./mlp 257 784 500 300 10 2 --iters 3
compute-sanitizer --tool memcheck --error-exitcode 1 ./mlp 100 37 53 29 10 1
./mlp 4093 1000 1990 1010 500 7 --iters 100
```

Repeat the timing command five times and use the median printed `per_iter_ms`:

```bash
for run in 1 2 3 4 5; do
    ./mlp 4093 1000 1990 1010 500 7 --iters 100 --skip-ref
done
```

## Run all experiments on the course allocation

From this folder, submit one job:

```bash
sbatch lab3.sbatch all
```

This builds and checks the baseline and H1–H5, measures five repetitions per
version, tests H1 at T=32, then sweeps the padded/fused/coarsened H5 kernel over
12 supported (T,C) combinations. It rechecks and times the sweep winner,
optionally profiles it with Nsight Compute, and plots the sweep. All comparisons
in this job use the same allocated L4. CPU-reference and sanitizer checks are
separate from timings. The script uses the course account/QoS and one L4.

Outputs are under `results/JOBID-all/`: individual raw logs, `timings.csv`,
`summary.csv`, `resources.csv`, `selection.txt`, `sweep.png`, and the selected
`final_student.cu`. The script restores the original `src/student.cu` on exit.
The reviewed winner is already installed in the submission's `src/student.cu`.

## Run one saved version or just the sweep

Each directory below contains its own standalone `student.cu`:

| Directory | Version |
|---|---|
| `experiments/00_naive/` | Student baseline |
| `experiments/01_tiling/` | H1: shared-memory tiling |
| `experiments/02_corner_turning/` | H2: coalesced weight loading |
| `experiments/03_fusion/` | H3: fused bias/ReLU |
| `experiments/04_coarsening/` | H4: two batch-row outputs per thread |
| `experiments/05_padding/` | H5: padded shared weight tile |

```bash
sbatch lab3.sbatch 01_tiling    # Any directory name from the table is accepted.
sbatch lab3.sbatch sweep        # Sweep H5 only; recheck the selected winner.
sbatch lab3.sbatch verify       # Check/time the submitted final implementation.
sbatch lab3.sbatch profile      # Profile the submitted final kernel only.
```

Use `all` for reported comparisons; separate debugging jobs may receive different
physical GPUs. The script temporarily copies one saved file into `src/student.cu`
and runs the supplied `make`. Copies remain outside `src/` to avoid duplicate
function definitions. T and C are compile-time constants; only the H5 file is
parameterized for the sweep. No environment-based variant dispatcher is needed.

`plot_sweep.py` is the small plotting helper used by the Slurm script. It runs
with the class system Python/matplotlib installation. To redraw a completed run:

```bash
/apps/python/3.11/bin/python plot_sweep.py results/JOBID-all
```

## Read the submitted results

Start with `report.md`. Its log guide explains `logs/`, the CSV columns and the
PASS/error fields. `timings.csv` holds individual repetitions; `summary.csv`
holds medians, and `resources.csv` holds queried kernel resources. `sweep.png`
is the extra-credit plot.
