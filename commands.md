# GPU Computing Commands

Run these commands in a terminal connected to HiPerGator from the repository directory.

## Request a GPU

Request one NVIDIA L4 GPU for a 15-minute interactive session:

```bash
srun --account=eel4930 \
  --partition=hpg-turin --gres=gpu:l4:1 \
  --ntasks=1 --cpus-per-task=1 --mem=2G \
  --time=00:15:00 --pty bash -i
```

Wait for the compute-node shell prompt before continuing.

## Load CUDA

```bash
module load cuda/12.8.1
```

## Compile

Compile the vector addition example for the L4 GPU:

```bash
nvcc -std=c++17 -arch=sm_89 vector_add.cu -o vector_add
```

## Run

```bash
./vector_add
```

## Release the GPU

Exit the interactive session when finished:

```bash
exit
```
