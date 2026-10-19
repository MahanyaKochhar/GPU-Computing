#!/bin/bash
#SBATCH --job-name=mat_mul
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=mat_mul_%j.out
#SBATCH --error=mat_mul_%j.err

set -euo pipefail
cd /blue/eel4930/kochharm/code/lab_2
module load cuda/12.8.1

printf "\n===== Test environment =====\n\n"
hostname
lscpu | grep -m 1 "Model name:"
nvidia-smi --query-gpu=name,driver_version --format=csv
nvcc --version
printf "\n===== Build =====\n\n"
nvcc -arch=sm_89 -O2 -lineinfo -std=c++17 mat_mul.cu -o mat_mul

for shape in "16 16" "32 8"; do
    read -r bx by <<< "$shape"
    printf "\n===== Kernel timings: block %s x %s =====\n\n" "$bx" "$by"
    ./mat_mul --M 1 --K 1 --N 1 --block_x "$bx" --block_y "$by"
    ./mat_mul --M 3 --K 5 --N 2 --block_x "$bx" --block_y "$by"
    ./mat_mul --M 16 --K 16 --N 16 --block_x "$bx" --block_y "$by"
    ./mat_mul --M 31 --K 17 --N 50 --block_x "$bx" --block_y "$by"
    ./mat_mul --M 65 --K 33 --N 129 --block_x "$bx" --block_y "$by"
done

# Sanitizer runs are separate from the timing results above.
printf "\n===== Compute Sanitizer (exclude these timings) =====\n"
for shape in "16 16" "32 8"; do
    read -r bx by <<< "$shape"
    printf "\n----- Memcheck: M=31 K=17 N=50, block %s x %s -----\n\n" "$bx" "$by"
    compute-sanitizer --tool memcheck --error-exitcode 1 ./mat_mul --M 31 --K 17 --N 50 --block_x "$bx" --block_y "$by"
done

printf "\n===== All test cases and sanitizer checks completed =====\n"
