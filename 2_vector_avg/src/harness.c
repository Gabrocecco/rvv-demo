/*
 * harness.c - timing and checking of the vector average. Do not edit.
 *
 * Usage:   ./vector_avg [-n=N] [-kernel=K] [-reps=R] [-label=L]
 *   -n       number of elements of the vector (default 16777216)
 *   -kernel  rvv:     vector_avg_rvv in vector_avg.c (default)
 *            scalar:  vector_avg_scalar in vector_avg.c, the reference with one loop
 *   -reps    repetitions, the best time is kept (default 10)
 *   -label   name printed in the first column instead of the kernel (default:
 *            the kernel), e.g. -label=autovec for the scalar kernel of a build
 *            without -fno-tree-vectorize (the same C code, auto-vectorized by gcc)
 * Output:  kernel n seconds GB/s GFLOP/s check
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/*
 * Element type, chosen at build time:
 *   -DFP64   fp64: data and sums in double
 *   -DFP32   fp32: data and sums in float
 *   -DFP16   fp16: data in _Float16, sums (and results) in float
 *            (RVV: -march=rv64gcv_zfh_zvfh)
 */
#if defined(FP64)
typedef double   elem_t;                        /* data            */
typedef double   sum_t;                         /* sums, results   */
#elif defined(FP32)
typedef float    elem_t;
typedef float    sum_t;
#elif defined(FP16)
typedef _Float16 elem_t;
typedef float    sum_t;
#else
#error "build with -DFP64, -DFP32 or -DFP16"
#endif

sum_t vector_avg_scalar(int n, const elem_t *a);
sum_t vector_avg_rvv(int n, const elem_t *a);

double now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + t.tv_nsec * 1e-9;
}

unsigned long rng = 42;
float random_value(void)                        /* in [0, 1) */
{
	rng ^= rng << 13;
	rng ^= rng >> 7;
	rng ^= rng << 17;
	return (rng >> 40) * (1.0f / 16777216.0f);
}

/*
 * Check avg against a reference in double. A float sum of n values is not
 * exact and its rounding depends on the order of the additions (scalar and
 * RVV add in a different order): relative tolerance 1e-3.
 * Beyond n ~ 2^25 the scalar fp32 sum stalls (sum > 2^24: adding a value
 * in [0, 1) no longer changes it) and the scalar kernel gives WRONG.
 */
int check(int n, const elem_t *a, sum_t avg)
{
	double sum = 0;
	for (int i = 0; i < n; i++)
		sum += a[i];
	double ref = sum / n;
	return fabs(avg - ref) <= 1e-3 * ref;
}

int main(int argc, char **argv)
{
	int n = 16777216, reps = 10;
	const char *kernel = "rvv";
	const char *label = NULL;
	for (int i = 1; i < argc; i++) {
		if (strncmp(argv[i], "-n=", 3) == 0)         n = atoi(argv[i] + 3);
		if (strncmp(argv[i], "-reps=", 6) == 0)      reps = atoi(argv[i] + 6);
		if (strncmp(argv[i], "-kernel=", 8) == 0)    kernel = argv[i] + 8;
		if (strncmp(argv[i], "-label=", 7) == 0)     label = argv[i] + 7;
	}

	int scalar = strcmp(kernel, "scalar") == 0;
	if (!scalar && strcmp(kernel, "rvv") != 0) {
		fprintf(stderr, "unknown kernel '%s' (scalar | rvv)\n", kernel);
		return 1;
	}

	elem_t *a = malloc(n * sizeof(elem_t));
	for (int i = 0; i < n; i++)
		a[i] = random_value();

	sum_t avg = 0;
	double best = 1e30;
	for (int r = 0; r < reps; r++) {
		double start = now();
		if (scalar)
			avg = vector_avg_scalar(n, a);
		else
			avg = vector_avg_rvv(n, a);
		double time = now() - start;
		if (time < best)
			best = time;
	}

	/* bytes: read a; flops: one add per element */
	printf("%s %d %.9f %.2f %.2f %s\n", label ? label : kernel, n, best,
	       1.0 * n * sizeof(elem_t) / best / 1e9, 1.0 * n / best / 1e9,
	       check(n, a, avg) ? "OK" : "WRONG");
	free(a);
	return 0;
}
