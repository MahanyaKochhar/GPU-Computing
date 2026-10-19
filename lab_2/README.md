# Lab 2: Matrix Multiplication and Image Blur

## Part A: Rectangular Matrix Multiplication

### Test environment

HiPerGator, one CPU thread on an AMD EPYC 9655P, NVIDIA L4, CUDA module `cuda/12.8.1` (nvcc `V12.8.93`). Both block shapes use the same kernel, inputs, GPU, and compiler flags.

### Build and run commands

#### Option 1: Interactive execution

Request a GPU allocation:

```bash
salloc --account=eel4930 --qos=eel4930 --partition=hpg-turin \
  --gres=gpu:l4:1 --ntasks=1 --cpus-per-task=1 --mem=4G --time=00:10:00
```

Once the allocation is granted, use its job ID to open a compute-node shell:

```bash
srun --jobid=<JOB_ID> --pty bash -i
```

Inside the compute-node shell:

```bash
cd /blue/eel4930/kochharm/code/lab_2

module load cuda/12.8.1

hostname

nvidia-smi --query-gpu=name,driver_version --format=csv

nvcc --version

nvcc -arch=sm_89 -O2 -lineinfo -std=c++17 mat_mul.cu -o mat_mul

for shape in "16 16" "32 8"; do
    read -r bx by <<< "$shape"
    ./mat_mul --M 1 --K 1 --N 1 --block_x "$bx" --block_y "$by"
    ./mat_mul --M 3 --K 5 --N 2 --block_x "$bx" --block_y "$by"
    ./mat_mul --M 16 --K 16 --N 16 --block_x "$bx" --block_y "$by"
    ./mat_mul --M 31 --K 17 --N 50 --block_x "$bx" --block_y "$by"
    ./mat_mul --M 65 --K 33 --N 129 --block_x "$bx" --block_y "$by"
done
```

Flags: `-arch=sm_89` targets the L4; `-O2` enables optimization; `-lineinfo` supplies sanitizer source locations; `-std=c++17` selects C++17. Use the same flags for both block shapes. Separate executables select the lab part, so the slides' `--part mm` option is unnecessary.

After all checks, leave the shell with `exit` and release the allocation with `scancel <JOB_ID>`.

#### Option 2: Batch execution

[mat_mul.sbatch](mat_mul.sbatch) builds, runs all five tests with both shapes, and runs memcheck:

```bash
sbatch mat_mul.sbatch

squeue -j <JOB_ID>

sacct -j <JOB_ID> --format=JobID,State,ExitCode

cat mat_mul_<JOB_ID>.out

cat mat_mul_<JOB_ID>.err
```

Both batch scripts use this checkout's absolute path and the allocation above; adjust the path/account if needed.

### Correctness verification and Compute Sanitizer

Every matrix element is compared with the CPU reference using `abs(got-ref) <= 1e-3 + 1e-3 * abs(ref)`; non-finite results fail. Run memcheck inside the GPU allocation after compilation:

```bash
compute-sanitizer --tool memcheck --error-exitcode 1 \
  ./mat_mul --M 31 --K 17 --N 50 --block_x 16 --block_y 16

compute-sanitizer --tool memcheck --error-exitcode 1 \
  ./mat_mul --M 31 --K 17 --N 50 --block_x 32 --block_y 8
```

Expected: `PASS` and `ERROR SUMMARY: 0 errors`. Memcheck checks device memory accesses; `--error-exitcode 1` fails the job on a detected error. Its instrumented timings are excluded below.

### Timing method

CPU time uses `std::chrono::steady_clock` around the single-threaded CPU function. GPU time uses CUDA events around the kernel, with synchronization on the stop event. Both use 10 warm-ups and the median of 31 runs. Allocation, copies, file I/O, and verification are excluded.

Speedup is CPU time divided by GPU kernel time; values above 1 mean the GPU kernel was faster. CPU time is measured separately for each block-shape run. For the smallest inputs, timer overhead is a noticeable part of CPU time.

### Results

Results log: [mat_mul_46737290.out](mat_mul_46737290.out), node `c0606a-s8.ufhpc`, driver `580.178.04`. All 10 tests passed, both memchecks reported zero errors, and stderr was empty.

#### Block shape: 16 × 16

| M | K | N | CPU (ms) | GPU (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 0.000030 | 0.003072 | 0.010× |
| 3 | 5 | 2 | 0.000031 | 0.006144 | 0.005× |
| 16 | 16 | 16 | 0.001192 | 0.003840 | 0.310× |
| 31 | 17 | 50 | 0.007161 | 0.004096 | 1.748× |
| 65 | 33 | 129 | 0.081783 | 0.004096 | 19.967× |

#### Block shape: 32 × 8

| M | K | N | CPU (ms) | GPU (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 0.000020 | 0.003232 | 0.006× |
| 3 | 5 | 2 | 0.000030 | 0.003072 | 0.010× |
| 16 | 16 | 16 | 0.001222 | 0.005952 | 0.205× |
| 31 | 17 | 50 | 0.007161 | 0.004032 | 1.776× |
| 65 | 33 | 129 | 0.083797 | 0.005120 | 16.367× |

### Timing observations

The CPU was faster for the three smallest matrices. At `(31,17,50)`, the GPU was about 1.75–1.78× faster; at `(65,33,129)`, it was 19.97× faster with `16 × 16` and 16.37× with `32 × 8`. The larger inputs give each launch more work, while launch overhead matters more for the small tests. Neither block shape was fastest for every case.

### AI assistance

ChatGPT helped with arguments, timing code and batch commands. I verified the same by running the code with the generated commands.

## Part B: Image Blur

### Test environment

Same HiPerGator L4, CUDA toolkit, compiler flags, and allocation as Part A. Python 3 with Pillow prepares the input images.

### Input preparation

The course materials originate at `/blue/eel4930/share/lab02_materials/`; the converter and supplied images are already in this directory. Create the virtual environment and generate the three public test images:

```bash
cd /blue/eel4930/kochharm/code/lab_2

python3 -m venv .venv

.venv/bin/python -m pip install Pillow

.venv/bin/python convert_grayscale.py images/kitten_grayscale.png --public-tests
```

| Input | Width × height | Radius |
|---|---|---:|
| `public_test_images/test_1x1.pgm` | 1 × 1 | 1 |
| `public_test_images/test_3x5.pgm` | 3 × 5 | 1 |
| `public_test_images/test_17x19.pgm` | 17 × 19 | 2 |
| `images/irr_grayscale_test_image.pgm` | 899 × 719 | 2 |

The irregular input is the supplied end-to-end test; `R=2` is the chosen radius. For another PNG/JPEG input:

```bash
.venv/bin/python convert_grayscale.py photo.png photo_grayscale.pgm
```

The CUDA program reads PGM only: comment-free `P5`, maximum value 255, and a newline before the raster, as produced by the converter.

### Build and run commands

#### Option 1: Interactive execution

Acquire and enter a GPU allocation using Part A's `salloc`/`srun` commands, then:

```bash
cd /blue/eel4930/kochharm/code/lab_2

module load cuda/12.8.1

hostname

nvidia-smi --query-gpu=name,driver_version --format=csv

nvcc --version

nvcc -arch=sm_89 -O2 -lineinfo -std=c++17 image_blur.cu -o image_blur

for shape in "16 16" "32 8"; do
    read -r bx by <<< "$shape"
    ./image_blur --input public_test_images/test_1x1.pgm --R 1 --block_x "$bx" --block_y "$by"
    ./image_blur --input public_test_images/test_3x5.pgm --R 1 --block_x "$bx" --block_y "$by"
    ./image_blur --input public_test_images/test_17x19.pgm --R 2 --block_x "$bx" --block_y "$by"
    ./image_blur --input images/irr_grayscale_test_image.pgm --R 2 --block_x "$bx" --block_y "$by"
done
```

`--input` is required; defaults are `R=1` and an `8 × 8` block. `photo.pgm` produces `photo_output.pgm` beside the input; manual reruns overwrite it. Use `--output path/to/result.pgm` to choose a different location. After checking, use `exit` and `scancel <JOB_ID>`.

#### Option 2: Batch execution

[image_blur.sbatch](image_blur.sbatch) regenerates public tests, builds, tests both shapes, and runs memcheck. Complete the virtual-environment setup first.

```bash
sbatch image_blur.sbatch

squeue -j <JOB_ID>

sacct -j <JOB_ID> --format=JobID,State,ExitCode

cat image_blur_<JOB_ID>.out

cat image_blur_<JOB_ID>.err
```

The batch script uses `--output` to save each shape directly in `image_blur_results/<JOB_ID>/`, including the irregular image and sanitizer outputs.

### Correctness verification and Compute Sanitizer

Every output byte, including borders, must match the CPU reference exactly. Run memcheck on the irregular input inside a GPU allocation:

```bash
compute-sanitizer --tool memcheck --error-exitcode 1 \
  ./image_blur --input images/irr_grayscale_test_image.pgm --R 2 --block_x 16 --block_y 16

compute-sanitizer --tool memcheck --error-exitcode 1 \
  ./image_blur --input images/irr_grayscale_test_image.pgm --R 2 --block_x 32 --block_y 8
```

Expected: `PASS` and `ERROR SUMMARY: 0 errors`. Sanitizer timings are excluded below.

### Timing method

Same as Part A: 10 warm-ups, then 31 runs for each CPU and GPU measurement. The CPU timer covers `blur_cpu()`; CUDA events cover only the blur kernel. Image loading, saving, transfers, and verification are excluded. Speedup is CPU time divided by GPU kernel time.

### Results

Results log: [image_blur_46740006.out](image_blur_46740006.out), node `c0606a-s4.ufhpc`, driver `580.178.04`. All 8 tests passed, both memchecks reported zero errors, and stderr was empty.

#### Block shape: 16 × 16

| Width × height | Radius | CPU (ms) | GPU (ms) | Speedup |
|---|---:|---:|---:|---:|
| 1 × 1 | 1 | 0.000030 | 0.003872 | 0.008× |
| 3 × 5 | 1 | 0.000100 | 0.004096 | 0.024× |
| 17 × 19 | 2 | 0.004617 | 0.004096 | 1.127× |
| 899 × 719 | 2 | 9.156429 | 0.026336 | 347.677× |

#### Block shape: 32 × 8

| Width × height | Radius | CPU (ms) | GPU (ms) | Speedup |
|---|---:|---:|---:|---:|
| 1 × 1 | 1 | 0.000030 | 0.004000 | 0.007× |
| 3 × 5 | 1 | 0.000100 | 0.004096 | 0.024× |
| 17 × 19 | 2 | 0.007361 | 0.004096 | 1.797× |
| 899 × 719 | 2 | 9.204923 | 0.025600 | 359.567× |

Saved images: [image_blur_results/46740006/](image_blur_results/46740006/).

### Timing observations

For the irregular image, `16 × 16` took 0.026336 ms on the GPU and 9.156429 ms on the CPU (347.68× speedup). With `32 × 8`, the times were 0.025600 ms and 9.204923 ms (359.57× speedup). The GPU times were close; CPU timing also varied between runs. These speedups exclude image loading, saving, and CPU/GPU transfers.

### AI assistance

ChatGPT helped incorporate the supplied image-loading helpers into `image_blur.cu` and provided commands to compile and run the code. I verified by running the same.
