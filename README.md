# GPU Computing — EEL4930

CUDA implementations and experiment reports for the GPU Computing course at the University of Florida. The labs progress from basic GPU execution to multidimensional workloads and performance optimization.

## [Lab 1: Vector Addition](lab_1/README.md)

### Problem Statement

Add two vectors element by element and determine how GPU computation, memory transfers, and allocation affect performance compared with a CPU.

### What Was Implemented

A CPU reference and a CUDA kernel with one thread per output element, including boundary checks for arbitrary vector lengths. Correctness checks and separate kernel, transfer-inclusive, and allocation-inclusive timings show the difference between kernel speedup and application speedup.

## [Lab 2: Matrix Multiplication and Image Blur](lab_2/README.md)

### Problem Statement

Compute rectangular matrix products and blur grayscale images by averaging neighboring pixels, using two-dimensional CUDA grids while handling irregular sizes and image boundaries.

### What Was Implemented

CPU references and CUDA kernels for both workloads, with comparisons of `16 × 16` and `32 × 8` thread blocks. The lab includes grayscale image preparation, output image generation, correctness checks, Compute Sanitizer validation, and CPU/GPU timing after warmup.

## [Lab 3: MLP Inference Optimization](lab_3/mlp/README.md)

### Problem Statement

Accelerate inference through a three-layer multilayer perceptron (MLP) while preserving the CPU reference results, and explain which CUDA optimization techniques help or hurt performance.

### What Was Implemented

Starting from the supplied CPU reference and naive GPU baseline, five cumulative optimization attempts introduce shared-memory tiling, coalesced weight loading, bias/ReLU fusion, thread coarsening, and shared-memory padding. Saved kernel versions, a parameter sweep, profiling, sanitizer checks, and timing logs support the [optimization report](lab_3/mlp/report.md).

## Requirements

- NVIDIA CUDA Toolkit
- A CUDA-capable NVIDIA GPU; recorded experiments use an NVIDIA L4 on UF HiPerGator
- Slurm for the supplied batch scripts; additional dependencies and exact commands are listed in each lab's README
