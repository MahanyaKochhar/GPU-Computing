#!/bin/bash
#SBATCH --job-name=vector_add
#SBATCH --account=eel4930
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=vector_add_%j.out
#SBATCH --error=vector_add_%j.err

set -euo pipefail

cd /blue/eel4930/kochharm/code/lab_1
module load cuda/12.8.1

nvcc -O3 -std=c++17 -arch=sm_89 vector_add.cu -o vector_add

run_case()
{
    local n="$1"
    printf '\n===== N = %s =====\n' "$n"
    ./vector_add "$n"
}

run_case 1
run_case 255
run_case 256
run_case 257
run_case 1000
run_case 100000000

printf '\n===== All test cases completed =====\n'
