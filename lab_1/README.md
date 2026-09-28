# Vector Addition Results

## Test environment

- GPU model: NVIDIA L4
- System: University of Florida HiPerGator
- Scheduler: Slurm, `hpg-turin` partition, `eel4930` account
- Allocation: 1 L4 GPU, 1 task, 1 CPU, 4 GiB memory, 10-minute limit
- CUDA module: `cuda/12.8.1`
- GPU compute capability: 8.9
- Compiler: CUDA compilation tools 12.8, `V12.8.93`
- Compiler build: `cuda_12.8.r12.8/compiler.35583870_0`

### Toolkit Version

```text
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Fri_Feb_21_20:23:50_PST_2025
Cuda compilation tools, release 12.8, V12.8.93
Build cuda_12.8.r12.8/compiler.35583870_0
```

## Timing method

- Timer: host-side `std::chrono::steady_clock`
- Warm-up: 10 unmeasured kernel launches followed by `cudaDeviceSynchronize()`
- Measurements: one measured execution for each timing scope
- CPU time: CPU vector-add function only
- GPU kernel time: kernel launch, `cudaGetLastError()`, and `cudaDeviceSynchronize()`
- GPU copies + kernel time: two host-to-device copies, kernel launch, error check, synchronization, and one device-to-host copy
- GPU full time: three `cudaMalloc()` calls, copies, kernel launch, error check, synchronization, result copy, and three `cudaFree()` calls
- Vector initialization, result verification, and printing are outside all measured regions

## Build and run commands

Run the following commands from the `lab_1` directory.

### Option 1: Interactive allocation with `salloc` and `srun`

First request the resources:

```bash
salloc --account=eel4930 \
  --partition=hpg-turin \
  --gres=gpu:l4:1 \
  --ntasks=1 \
  --cpus-per-task=1 \
  --mem=4G \
  --time=00:10:00
```

When Slurm grants the allocation, it prints a job ID such as `12345678`. Use that job ID to open an interactive shell on the allocated compute node:

```bash
srun --jobid=<JOB_ID> --pty bash -i
```

Inside the compute-node shell, load CUDA, compile, and run the tests:

```bash
cd /blue/eel4930/kochharm/code/lab_1

module load cuda/12.8.1

nvcc -O2 -lineinfo vector_add.cu -o vector_add

./vector_add 1
./vector_add 255
./vector_add 256
./vector_add 257
./vector_add 1000
./vector_add 100000000
```

Leave the compute-node shell and release the allocation:

```bash
exit
scancel <JOB_ID>
```

### Option 2: Batch execution with `sbatch`

The supplied `vector_add.sbatch` script requests the GPU, builds the program, and runs all test cases. Submit it with:

```bash
sbatch vector_add.sbatch
```

The submission command prints the batch job ID. Check its state with:

```bash
squeue -j <JOB_ID>
```

The job creates separate files containing standard output and standard error:

```text
vector_add_<JOB_ID>.out
vector_add_<JOB_ID>.err
```

Read them after the job finishes:

```bash
cat vector_add_<JOB_ID>.out
cat vector_add_<JOB_ID>.err
```

## Correctness verification

Correctness evidence is recorded in the batch output from Slurm job `43696130`: [vector_add_43696130.out](vector_add_43696130.out). The file reports `PASS` for all six input sizes and ends with `===== All test cases completed =====`, showing that every command in the batch script completed successfully. For each test, `PASS` means every GPU result was within `1e-5` of the corresponding CPU reference result. Slurm recorded the job as `COMPLETED` with exit code `0:0` and an allocation of one NVIDIA L4 GPU. The corresponding [error file](vector_add_43696130.err) contains only an `nvcc` deprecation warning about offline compilation for GPU architectures earlier than compute capability 7.5; it contains no compilation, CUDA runtime, or verification errors.

## Results

The grid uses ceiling division:

```cpp
numBlocks = (N + threadsPerBlock - 1) / threadsPerBlock;
```

Normal integer division rounds down. Adding `threadsPerBlock - 1` makes it round up, creating enough blocks for all `N` elements when `N` is not an exact multiple of the block size. Any extra threads in the final block are kept from accessing the vectors by the kernel's memory guard.

| N | Blocks | Threads per block | Warm-ups | CPU/GPU match | CPU time (ms) | GPU kernel time (ms) | GPU copies + kernel time (ms) | GPU full time (ms) | CPU / GPU kernel speedup | CPU / GPU copies + kernel speedup | CPU / GPU full speedup |
|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 256 | 10 | PASS | 0.000090 | 0.006930 | 0.041493 | 0.162626 | 0.012987x | 0.002169x | 0.000553x |
| 255 | 1 | 256 | 10 | PASS | 0.000191 | 0.006280 | 0.028293 | 0.131189 | 0.030414x | 0.006751x | 0.001456x |
| 256 | 1 | 256 | 10 | PASS | 0.000201 | 0.006439 | 0.027081 | 0.129836 | 0.031216x | 0.007422x | 0.001548x |
| 257 | 2 | 256 | 10 | PASS | 0.000201 | 0.005678 | 0.026770 | 0.129426 | 0.035400x | 0.007508x | 0.001553x |
| 1,000 | 4 | 256 | 10 | PASS | 0.000411 | 0.006981 | 0.027892 | 0.134955 | 0.058874x | 0.014735x | 0.003045x |
| 100,000,000 | 390,625 | 256 | 10 | PASS | 33.288400 | 5.086560 | 62.896819 | 89.937181 | 6.544384x | 0.529254x | 0.370129x |

## Problem encountered

I expected application-level speedup from using the GPU for a large `N`. The GPU kernel was faster, but the complete GPU application was slower than the CPU implementation. 
With help from AI and additional reading, I understood that vector addition performs very little computation per element, while the GPU version must transfer both input vectors from host memory to device memory and transfer the result back. These host-device memory transfers and allocation costs outweighed the benefit of the faster kernel.

## AI assistance

ChatGPT was used for:

1. Generating HiPerGator commands for compiling and executing the program. I verified these commands by executing Slurm job `43696130`; its results are recorded in [vector_add_43696130.out](vector_add_43696130.out). Its [error file](vector_add_43696130.err) contains only the compiler deprecation warning described above.
2. Understanding the timing mechanism implemented with C++ `std::chrono` and CUDA synchronization. I verified the timing implementation by reviewing the measurements produced by job `43696130` for all six test sizes.
