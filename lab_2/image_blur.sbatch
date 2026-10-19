#!/bin/bash
#SBATCH --job-name=image_blur
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=image_blur_%j.out
#SBATCH --error=image_blur_%j.err

set -euo pipefail
cd /blue/eel4930/kochharm/code/lab_2
module load cuda/12.8.1

printf '\n===== Test environment =====\n\n'
hostname
lscpu | grep -m 1 "Model name:"
nvidia-smi --query-gpu=name,driver_version --format=csv
nvcc --version
printf '\n===== Build =====\n\n'
nvcc -arch=sm_89 -O2 -lineinfo -std=c++17 image_blur.cu -o image_blur

# Prepare the public images using the course converter.
.venv/bin/python convert_grayscale.py images/kitten_grayscale.png --public-tests

results_dir="image_blur_results/${SLURM_JOB_ID}"
mkdir -p "$results_dir"
for shape in "16 16" "32 8"; do
    read -r bx by <<< "$shape"
    printf '\n===== Kernel timings: block %s x %s =====\n\n' "$bx" "$by"
    ./image_blur --input public_test_images/test_1x1.pgm --R 1 --block_x "$bx" --block_y "$by" --output "$results_dir/1x1_${bx}x${by}_output.pgm"
    ./image_blur --input public_test_images/test_3x5.pgm --R 1 --block_x "$bx" --block_y "$by" --output "$results_dir/3x5_${bx}x${by}_output.pgm"
    ./image_blur --input public_test_images/test_17x19.pgm --R 2 --block_x "$bx" --block_y "$by" --output "$results_dir/17x19_${bx}x${by}_output.pgm"
    ./image_blur --input images/irr_grayscale_test_image.pgm --R 2 --block_x "$bx" --block_y "$by" --output "$results_dir/irregular_${bx}x${by}_output.pgm"
done

printf '\n===== Compute Sanitizer (exclude these timings) =====\n'
for shape in "16 16" "32 8"; do
    read -r bx by <<< "$shape"
    printf '\n----- Memcheck: irregular image, R=2, block %s x %s -----\n\n' "$bx" "$by"
    compute-sanitizer --tool memcheck --error-exitcode 1 ./image_blur --input images/irr_grayscale_test_image.pgm --R 2 --block_x "$bx" --block_y "$by" --output "$results_dir/sanitized_${bx}x${by}.pgm"
done
printf '\n===== All blur tests and sanitizer checks completed =====\n'
