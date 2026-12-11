#!/bin/bash -l
#SBATCH -J vector_add
#SBATCH -p peak -N1 --exclusive --time=00:05:00
# Exercise 1 as one job: from this folder, sbatch run.sh (log in slurm-<jobid>.out)
[ -d src ] || { echo "submit from the exercise folder: cd ~/rvv-demo/1_vector_add && sbatch run.sh"; exit 1; }
module load gcc-14.2.0
H=$(hostname -s)
echo $H
mkdir -p bin my_results

gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP64 src/harness.c src/vector_add.c -lm -o bin/vector_add_f64
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP64 src/harness.c src/vector_add.c -lm -o bin/vector_add_f64_autovec
gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP32 src/harness.c src/vector_add.c -lm -o bin/vector_add
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP32 src/harness.c src/vector_add.c -lm -o bin/vector_add_autovec
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math -fno-tree-vectorize -DFP16 src/harness.c src/vector_add.c -lm -o bin/vector_add_f16
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math                     -DFP16 src/harness.c src/vector_add.c -lm -o bin/vector_add_f16_autovec

for t in _f64 "" _f16; do
    for n in 4096 65536 1048576 16777216; do
        taskset -c 63 bin/vector_add$t           -kernel=scalar -n=$n
        taskset -c 63 bin/vector_add${t}_autovec -kernel=scalar -label=autovec -n=$n
        taskset -c 63 bin/vector_add$t           -kernel=rvv    -n=$n
    done | tee my_results/${H}_vector_add$t.txt
done
