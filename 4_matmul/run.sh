#!/bin/bash -l
#SBATCH -J matmul
#SBATCH -p peak -N1 --exclusive --time=00:05:00
# Exercise 4 as one job: from this folder, sbatch run.sh (log in slurm-<jobid>.out)
[ -d src ] || { echo "submit from the exercise folder: cd ~/rvv-demo/4_matmul && sbatch run.sh"; exit 1; }
module load gcc-14.2.0
H=$(hostname -s)
echo $H
mkdir -p bin my_results

gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP64 src/harness.c src/matmul.c -lm -o bin/matmul_f64
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP64 src/harness.c src/matmul.c -lm -o bin/matmul_f64_autovec
gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP32 src/harness.c src/matmul.c -lm -o bin/matmul
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP32 src/harness.c src/matmul.c -lm -o bin/matmul_autovec
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math -fno-tree-vectorize -DFP16 src/harness.c src/matmul.c -lm -o bin/matmul_f16
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math                     -DFP16 src/harness.c src/matmul.c -lm -o bin/matmul_f16_autovec

for t in _f64 "" _f16; do
    for n in 128 256 512 1024; do
        taskset -c 63 bin/matmul$t           -kernel=scalar -n=$n
        taskset -c 63 bin/matmul${t}_autovec -kernel=scalar -label=autovec -n=$n
        taskset -c 63 bin/matmul$t           -kernel=rvv    -n=$n
    done | tee my_results/${H}_matmul$t.txt
done
