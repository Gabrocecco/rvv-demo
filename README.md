# rvv-demo

Commands of Lab 2 (Computer Architectures M): RISC-V Vector (RVV) intrinsics, as in the slides.

## Access to Monte Cimone

```bash
# on your computer: copy the repo to your home (shared by login and nodes)
cd && git clone https://github.com/Gabrocecco/rvv-demo
python3 -m venv ~/.venv-rvv-demo             # python environment for the plots (outside the repo)
source ~/.venv-rvv-demo/bin/activate         # again in every new terminal
pip install numpy matplotlib
scp -P 2223 -r rvv-demo <user>@beta.dei.unibo.it:
ssh -p 2223 <user>@beta.dei.unibo.it         # ssh into the login node

# on the login node: every run is a Slurm job on a Sophgo SG2044 node (mc-peak-1 | mc-peak-2)
cd ~/rvv-demo/0_hello_world
cat run.sh                                   # job script: #SBATCH options, compile and run src/hello.c, node info
sbatch run.sh                                # submit the job, prints the <jobid>
squeue -u $USER                              # job state: PD pending, R running, gone when done
cat slurm-<jobid>.out                        # Hello world from mc-peak-1, then ISA, cores, caches, topology, memory
```

## Exercise 1: vector add

```bash
# edit vector_add_rvv in src/vector_add.c for fp64, fp32 and fp16, then on the login node submit run.sh
cd ~/rvv-demo/1_vector_add && sbatch run.sh   # log in slurm-<jobid>.out, wait with squeue -u $USER
tail -f slurm-<jobid>.out                     # while it runs: output and errors (gcc, run), Ctrl-C to stop
cat slurm-<jobid>.out                         # when it is done

# what run.sh executes on the node
module load gcc-14.2.0
H=$(hostname -s)                            # mc-peak-1 | mc-peak-2, prefix of the result files
mkdir -p bin my_results

# compile each type twice
# (-ffast-math: gcc may reorder the float sums, as rvv does; fp16 needs zfh and zvfh)
gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP64 src/harness.c src/vector_add.c -lm -o bin/vector_add_f64             # fp64: scalar (baseline) and rvv
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP64 src/harness.c src/vector_add.c -lm -o bin/vector_add_f64_autovec     # fp64: same scalar C code, auto-vectorized by gcc
gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP32 src/harness.c src/vector_add.c -lm -o bin/vector_add                 # fp32
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP32 src/harness.c src/vector_add.c -lm -o bin/vector_add_autovec
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math -fno-tree-vectorize -DFP16 src/harness.c src/vector_add.c -lm -o bin/vector_add_f16            # fp16
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math                     -DFP16 src/harness.c src/vector_add.c -lm -o bin/vector_add_f16_autovec

# scalar vs autovec vs rvv for fp64, fp32, fp16, 2^12 .. 2^24 elements per vector, pinned on core 63 (last column: OK)   (~10 s)
for t in _f64 "" _f16; do
    for n in 4096 65536 1048576 16777216; do
        taskset -c 63 bin/vector_add$t           -kernel=scalar -n=$n
        taskset -c 63 bin/vector_add${t}_autovec -kernel=scalar -label=autovec -n=$n
        taskset -c 63 bin/vector_add$t           -kernel=rvv    -n=$n
    done | tee my_results/${H}_vector_add$t.txt
done

# on your computer
cd rvv-demo/1_vector_add
scp -P 2223 -r '<user>@beta.dei.unibo.it:rvv-demo/1_vector_add/my_results' .
python3 plot/plot.py my_results            # -> my_images/<host>/: per type, and fp64 vs fp32 vs fp16
# (a type not written yet prints WRONG: the plot skips its lines and shows the others)
```

## Exercise 2: vector average (reduction)

```bash
# edit vector_avg_rvv in src/vector_avg.c for fp64, fp32 and fp16, then on the login node submit run.sh
cd ~/rvv-demo/2_vector_avg && sbatch run.sh   # log in slurm-<jobid>.out, wait with squeue -u $USER
tail -f slurm-<jobid>.out                     # while it runs: output and errors (gcc, run), Ctrl-C to stop
cat slurm-<jobid>.out                         # when it is done

# what run.sh executes on the node
module load gcc-14.2.0
H=$(hostname -s)                            # mc-peak-1 | mc-peak-2, prefix of the result files
mkdir -p bin my_results

# compile each type twice
# (-ffast-math: gcc may reorder the float sums, as rvv does; fp16 needs zfh and zvfh)
gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP64 src/harness.c src/vector_avg.c -lm -o bin/vector_avg_f64             # fp64: scalar (baseline) and rvv
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP64 src/harness.c src/vector_avg.c -lm -o bin/vector_avg_f64_autovec     # fp64: same scalar C code, auto-vectorized by gcc
gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP32 src/harness.c src/vector_avg.c -lm -o bin/vector_avg                 # fp32
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP32 src/harness.c src/vector_avg.c -lm -o bin/vector_avg_autovec
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math -fno-tree-vectorize -DFP16 src/harness.c src/vector_avg.c -lm -o bin/vector_avg_f16            # fp16
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math                     -DFP16 src/harness.c src/vector_avg.c -lm -o bin/vector_avg_f16_autovec

# scalar vs autovec vs rvv for fp64, fp32, fp16, 2^12 .. 2^24 elements, pinned on core 63 (last column: OK)   (~5 s)
for t in _f64 "" _f16; do
    for n in 4096 65536 1048576 16777216; do
        taskset -c 63 bin/vector_avg$t           -kernel=scalar -n=$n
        taskset -c 63 bin/vector_avg${t}_autovec -kernel=scalar -label=autovec -n=$n
        taskset -c 63 bin/vector_avg$t           -kernel=rvv    -n=$n
    done | tee my_results/${H}_vector_avg$t.txt
done

# on your computer
cd rvv-demo/2_vector_avg
scp -P 2223 -r '<user>@beta.dei.unibo.it:rvv-demo/2_vector_avg/my_results' .
python3 plot/plot.py my_results            # -> my_images/<host>/: per type, and fp64 vs fp32 vs fp16
# (a type not written yet prints WRONG: the plot skips its lines and shows the others)
```

## Exercise 3: matrix-vector product (gemv)

```bash
# edit gemv_rvv in src/gemv.c for fp64, fp32 and fp16, then on the login node submit run.sh
cd ~/rvv-demo/3_gemv && sbatch run.sh         # log in slurm-<jobid>.out, wait with squeue -u $USER
tail -f slurm-<jobid>.out                     # while it runs: output and errors (gcc, run), Ctrl-C to stop
cat slurm-<jobid>.out                         # when it is done

# what run.sh executes on the node
module load gcc-14.2.0
H=$(hostname -s)                            # mc-peak-1 | mc-peak-2, prefix of the result files
mkdir -p bin my_results

# compile each type twice
# (-ffast-math: gcc may reorder the float sums, as rvv does; fp16 needs zfh and zvfh)
gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP64 src/harness.c src/gemv.c -lm -o bin/gemv_f64             # fp64: scalar (baseline) and rvv
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP64 src/harness.c src/gemv.c -lm -o bin/gemv_f64_autovec     # fp64: same scalar C code, auto-vectorized by gcc
gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP32 src/harness.c src/gemv.c -lm -o bin/gemv                 # fp32
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP32 src/harness.c src/gemv.c -lm -o bin/gemv_autovec
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math -fno-tree-vectorize -DFP16 src/harness.c src/gemv.c -lm -o bin/gemv_f16            # fp16
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math                     -DFP16 src/harness.c src/gemv.c -lm -o bin/gemv_f16_autovec

# scalar vs autovec vs rvv for fp64, fp32, fp16, n x n matrix, pinned on core 63 (last column: OK)   (~5 s)
for t in _f64 "" _f16; do
    for n in 256 1024 2048 4096; do
        taskset -c 63 bin/gemv$t           -kernel=scalar -n=$n
        taskset -c 63 bin/gemv${t}_autovec -kernel=scalar -label=autovec -n=$n
        taskset -c 63 bin/gemv$t           -kernel=rvv    -n=$n
    done | tee my_results/${H}_gemv$t.txt
done

# on your computer
cd rvv-demo/3_gemv
scp -P 2223 -r '<user>@beta.dei.unibo.it:rvv-demo/3_gemv/my_results' .
python3 plot/plot.py my_results            # -> my_images/<host>/: per type, and fp64 vs fp32 vs fp16
# (a type not written yet prints WRONG: the plot skips its lines and shows the others)
```

## Exercise 4: matrix multiplication, B stored by columns

```bash
# edit matmul_rvv in src/matmul.c for fp64, fp32 and fp16, then on the login node submit run.sh
cd ~/rvv-demo/4_matmul && sbatch run.sh       # log in slurm-<jobid>.out, wait with squeue -u $USER
tail -f slurm-<jobid>.out                     # while it runs: output and errors (gcc, run), Ctrl-C to stop
cat slurm-<jobid>.out                         # when it is done

# what run.sh executes on the node
module load gcc-14.2.0
H=$(hostname -s)                            # mc-peak-1 | mc-peak-2, prefix of the result files
mkdir -p bin my_results

# compile each type twice
# (-ffast-math: gcc may reorder the float sums, as rvv does; fp16 needs zfh and zvfh)
gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP64 src/harness.c src/matmul.c -lm -o bin/matmul_f64             # fp64: scalar (baseline) and rvv
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP64 src/harness.c src/matmul.c -lm -o bin/matmul_f64_autovec     # fp64: same scalar C code, auto-vectorized by gcc
gcc -O3 -march=rv64gcv          -ffast-math -fno-tree-vectorize -DFP32 src/harness.c src/matmul.c -lm -o bin/matmul                 # fp32
gcc -O3 -march=rv64gcv          -ffast-math                     -DFP32 src/harness.c src/matmul.c -lm -o bin/matmul_autovec
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math -fno-tree-vectorize -DFP16 src/harness.c src/matmul.c -lm -o bin/matmul_f16            # fp16
gcc -O3 -march=rv64gcv_zfh_zvfh -ffast-math                     -DFP16 src/harness.c src/matmul.c -lm -o bin/matmul_f16_autovec

# scalar vs autovec vs rvv for fp64, fp32, fp16, n x n matrices, pinned on core 63 (last column: OK)   (~10 s)
for t in _f64 "" _f16; do
    for n in 128 256 512 1024; do
        taskset -c 63 bin/matmul$t           -kernel=scalar -n=$n
        taskset -c 63 bin/matmul${t}_autovec -kernel=scalar -label=autovec -n=$n
        taskset -c 63 bin/matmul$t           -kernel=rvv    -n=$n
    done | tee my_results/${H}_matmul$t.txt
done

# on your computer
cd rvv-demo/4_matmul
scp -P 2223 -r '<user>@beta.dei.unibo.it:rvv-demo/4_matmul/my_results' .
python3 plot/plot.py my_results            # -> my_images/<host>/: per type, and fp64 vs fp32 vs fp16
# (a type not written yet prints WRONG: the plot skips its lines and shows the others)
```
