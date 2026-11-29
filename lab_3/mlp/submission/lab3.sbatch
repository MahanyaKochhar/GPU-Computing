#!/bin/bash
#SBATCH --job-name=lab3_mlp
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=lab3_mlp_%j.out
#SBATCH --error=lab3_mlp_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the MLP project directory}"
# The assignment's `module load cuda gcc`, pinned to the tested toolchain.
module load cuda/12.8.1 gcc/12.2.0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export LC_ALL=C
mode="${1:-verify}"
output="$PWD/results/${SLURM_JOB_ID}-${mode}"
mkdir -p "$output/raw"
printf '%s\n' 'phase,experiment,tile,coarsen,repeat,iters,baseline_ms,student_ms,log' > "$output/timings.csv"
printf '%s\n' 'phase,experiment,tile,coarsen,baseline_median_ms,student_median_ms,speedup' > "$output/summary.csv"
printf '%s\n' 'phase,experiment,tile,coarsen,threads,kernel_max_threads,registers,shared_bytes,local_bytes,active_blocks,estimated_occupancy' > "$output/resources.csv"
hostname > "$output/environment.log"
module list >> "$output/environment.log" 2>&1
nvcc --version >> "$output/environment.log"
backup="${SLURM_TMPDIR:-/tmp}/lab3-student-${SLURM_JOB_ID}.cu"
cp src/student.cu "$backup"
trap 'cp "$backup" src/student.cu' EXIT
expected_gpu=""
expected_tile=""
expected_coarsen=""
expected_experiment=""

field() {
    awk -v tag="$2" -v key="$3" '$1 == tag {for(i=2;i<=NF;i++){split($i,a,"=");if(a[1]==key){print a[2];exit}}}' "$1"
}

run_logged() {
    local label="$1" status=0
    shift
    log="$output/raw/${label}.log"
    printf 'RUN %s\n' "$label"
    {
        printf 'command:'; printf ' %q' "$@"; printf '\n'
        "$@" || status=$?
        printf '\ncommand_exit=%d\n' "$status"
    } > "$log" 2>&1
    return "$status"
}

check_pass() {
    if ! rg -q '^RESULT PASS$' "$log"; then
        tail -30 "$log" >&2
        exit 1
    fi
    local uuid
    uuid="$(field "$log" '[student_device]' uuid)"
    [[ -n "$uuid" ]]
    if [[ -z "$expected_gpu" ]]; then expected_gpu="$uuid"; fi
    [[ "$uuid" == "$expected_gpu" ]] || { printf 'GPU changed during experiment\n' >&2; exit 1; }
    check_config
}

check_config() {
    if [[ -n "${expected_tile:-}" ]]; then
        [[ "$(field "$log" '[student_config]' tile)" == "$expected_tile" && \
           "$(field "$log" '[student_config]' coarsen)" == "$expected_coarsen" && \
           "$(field "$log" '[student_config]' experiment)" == "$expected_experiment" ]] || {
            printf 'Compiled configuration does not match requested T/C; rebuild required.\n' >&2
            exit 1
        }
    fi
}

build_source() {
    local source="$1" tile="$2" coarsen="$3" label="$4"
    sed -e "s/constexpr int TILE_WIDTH = [0-9]*;/constexpr int TILE_WIDTH = ${tile};/" \
        -e "s/constexpr int COARSEN_FACTOR = [0-9]*;/constexpr int COARSEN_FACTOR = ${coarsen};/" \
        "$source" > src/student.cu
    expected_tile="$tile"
    expected_coarsen="$coarsen"
    expected_experiment="$(awk -F'\"' '/^constexpr const char\* EXPERIMENT/{print $2}' src/student.cu)"
    run_logged "${label}_clean" make clean
    run_logged "${label}_build" make
    sha256sum src/student.cu >> "$log"
}

record_resources() {
    local phase="$1" name="$2" tile="$3" coarsen="$4"
    printf '%s,%s,%s,%s' "$phase" "$name" "$tile" "$coarsen" >> "$output/resources.csv"
    for key in threads kernel_max_threads registers shared_bytes local_bytes active_blocks estimated_occupancy; do
        printf ',%s' "$(field "$log" '[student_kernel]' "$key")" >> "$output/resources.csv"
    done
    printf '\n' >> "$output/resources.csv"
}

verify() {
    local label="$1" tile="$2" coarsen="$3" i=0
    for shape in '100 37 53 29 10 1' '257 784 500 300 10 2' '1000 100 70 40 10 3' \
                 '33 17 19 23 5 4' '64 64 64 64 64 5'; do
        read -ra args <<< "$shape"
        run_logged "${label}_correct_${i}" ./mlp "${args[@]}"
        check_pass
        i=$((i+1))
    done
    run_logged "${label}_readme_example" ./mlp 257 784 500 300 10 2 --iters 3
    check_pass
    run_logged "${label}_scalar" ./mlp 1 1 1 1 1 11 --iters 3
    check_pass
    for edge in -1 1; do
        run_logged "${label}_edge_${edge}" ./mlp "$((tile*coarsen+edge))" "$((tile+1))" \
            "$((tile-1))" "$((tile+1))" 5 "$((100+edge))" --iters 3
        check_pass
    done
    for tool in memcheck racecheck synccheck; do
        run_logged "${label}_${tool}" compute-sanitizer --tool "$tool" --error-exitcode 1 ./mlp 100 37 53 29 10 1
        check_pass
        if [[ "$tool" == racecheck ]]; then
            rg -q 'RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$log"
        else
            rg -q 'ERROR SUMMARY: 0 errors' "$log"
        fi
    done
    run_logged "${label}_benchmark_ref" ./mlp 4093 1000 1990 1010 500 7 --iters 100
    check_pass
}

time_kernel() {
    local phase="$1" name="$2" tile="$3" coarsen="$4" label="$5" baseline student
    local student_runs="$output/raw/${label}_student_values.txt"
    local baseline_runs="$output/raw/${label}_baseline_values.txt"
    : > "$student_runs"; : > "$baseline_runs"
    for repeat in 1 2 3 4 5; do
        run_logged "${label}_timing_${repeat}" ./mlp 4093 1000 1990 1010 500 7 --iters 100 --skip-ref
        check_pass
        baseline="$(field "$log" '[baseline]' per_iter_ms)"
        student="$(field "$log" '[student]' per_iter_ms)"
        [[ -n "$baseline" && -n "$student" ]]
        printf '%s\n' "$baseline" >> "$baseline_runs"
        printf '%s\n' "$student" >> "$student_runs"
        printf '%s,%s,%s,%s,%s,100,%s,%s,%s\n' "$phase" "$name" "$tile" "$coarsen" "$repeat" \
            "$baseline" "$student" "raw/${label}_timing_${repeat}.log" >> "$output/timings.csv"
    done
    baseline="$(sort -g "$baseline_runs" | sed -n '3p')"
    student="$(sort -g "$student_runs" | sed -n '3p')"
    printf '%s,%s,%s,%s,%s,%s,%s\n' "$phase" "$name" "$tile" "$coarsen" "$baseline" "$student" \
        "$(awk -v b="$baseline" -v s="$student" 'BEGIN{printf "%.6f",b/s}')" >> "$output/summary.csv"
}

attempt() {
    local name="$1" coarsen=1
    if [[ "$name" == 04_coarsening || "$name" == 05_padding ]]; then coarsen=2; fi
    build_source "experiments/${name}/student.cu" 16 "$coarsen" "$name"
    run_logged "${name}_resources" ./mlp 100 37 53 29 10 1
    check_pass
    record_resources attempt "$name" 16 "$coarsen"
    verify "$name" 16 "$coarsen"
    time_kernel attempt "$name" 16 "$coarsen" "$name"
}

sweep() {
    local accepted=0 label tile coarsen
    for tile in 8 16 32 24 4; do
        factors='1 2 4 8'
        if [[ "$tile" == 24 ]]; then factors='8 4 2 1'; fi
        for coarsen in $factors; do
            label="sweep_t${tile}_c${coarsen}"
            build_source experiments/05_padding/student.cu "$tile" "$coarsen" "$label"
            if ! run_logged "${label}_resources" ./mlp 100 37 53 29 10 1; then
                check_config
                if rg -q '^STUDENT_CONFIG_ERROR kernel exceeds queried resource limits$' "$log"; then
                    record_resources unsupported 05_padding "$tile" "$coarsen"
                    continue
                fi
                tail -30 "$log" >&2; exit 1
            fi
            check_pass
            record_resources sweep 05_padding "$tile" "$coarsen"
            verify "$label" "$tile" "$coarsen"
            time_kernel sweep 05_padding "$tile" "$coarsen" "$label"
            accepted=$((accepted+1))
            if (( accepted == 12 )); then break 2; fi
        done
    done
    (( accepted == 12 ))
    local best median
    best="$(awk -F, '$1=="sweep"{print $6","$3","$4}' "$output/summary.csv" | sort -t, -k1,1g -k3,3n -k2,2n | sed -n '1p')"
    IFS=, read -r median tile coarsen <<< "$best"
    printf 'tile=%s\ncoarsen=%s\nsweep_median_ms=%s\n' "$tile" "$coarsen" "$median" > "$output/selection.txt"
    build_source experiments/05_padding/student.cu "$tile" "$coarsen" final
    verify final "$tile" "$coarsen"
    time_kernel final final "$tile" "$coarsen" final
    cp src/student.cu "$output/final_student.cu"
}

profile_kernel() {
    if command -v ncu >/dev/null 2>&1; then
        run_logged final_profile ncu --set full --kernel-name regex:matmul_tiled \
            --launch-count 3 --export "$output/profile" \
            ./mlp 4093 1000 1990 1010 500 7 --iters 1 --skip-baseline
        check_pass
    else
        printf 'Nsight Compute is unavailable; no profiler counters collected.\n' > "$output/raw/profile_unavailable.log"
    fi
}

case "$mode" in
    all)
        for name in 00_naive 01_tiling 02_corner_turning 03_fusion 04_coarsening 05_padding; do attempt "$name"; done
        build_source experiments/01_tiling/student.cu 32 1 tile_tuning
        verify tile_tuning 32 1
        time_kernel tuning 01_tiling 32 1 tile_tuning
        sweep
        profile_kernel
        ;;
    sweep) sweep ;;
    verify)
        run_logged final_clean make clean
        run_logged final_build make
        tile="$(sed -n 's/^constexpr int TILE_WIDTH = \([0-9]*\);$/\1/p' src/student.cu)"
        coarsen="$(sed -n 's/^constexpr int COARSEN_FACTOR = \([0-9]*\);$/\1/p' src/student.cu)"
        [[ -n "$tile" && -n "$coarsen" ]]
        expected_tile="$tile"
        expected_coarsen="$coarsen"
        expected_experiment="$(awk -F'\"' '/^constexpr const char\* EXPERIMENT/{print $2}' src/student.cu)"
        verify final "$tile" "$coarsen"
        time_kernel final final "$tile" "$coarsen" final
        ;;
    profile)
        run_logged final_clean make clean
        run_logged final_build make
        profile_kernel
        ;;
    00_naive|01_tiling|02_corner_turning|03_fusion|04_coarsening|05_padding) attempt "$mode" ;;
    *) printf 'Use all, sweep, verify, profile, or an experiment directory name.\n' >&2; exit 2 ;;
esac
if [[ "$mode" == all || "$mode" == sweep ]]; then
    /apps/python/3.11/bin/python plot_sweep.py "$output"
fi
printf 'All requested checks passed.\n' > "$output/COMPLETE"
printf 'COMPLETE %s\n' "$output"
