/*
 * harness.c - timing and checking of the matrix-vector product. Do not edit.
 *
 * Usage:   ./gemv [-n=N] [-kernel=K] [-reps=R] [-label=L]
 *   -n       matrix size, n x n elements (default 4096)
 *   -kernel  rvv:     gemv_rvv in gemv.c (default)
 *            scalar:  gemv_scalar in gemv.c, the reference with two loops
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

void gemv_scalar(int n, const elem_t *A, const elem_t *x, sum_t *y);
void gemv_rvv(int n, const elem_t *A, const elem_t *x, sum_t *y);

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
 * Check y == A * x, row by row, against a reference in double. The float
 * rounding depends on the order of the additions: relative tolerance 1e-4.
 */
int check(int n, const elem_t *A, const elem_t *x, const sum_t *y)
{
	for (int i = 0; i < n; i++) {
		double ref = 0;
		for (int j = 0; j < n; j++)
			ref += (double)A[i*n + j] * x[j];
		if (fabs(y[i] - ref) > 1e-4 * ref)
			return 0;
	}
	return 1;
}

int main(int argc, char **argv)
{
	int n = 4096, reps = 10;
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

	elem_t *A = malloc((size_t)n * n * sizeof(elem_t));
	elem_t *x = malloc(n * sizeof(elem_t));
	sum_t *y = malloc(n * sizeof(sum_t));
	for (size_t i = 0; i < (size_t)n * n; i++)
		A[i] = random_value();
	for (int i = 0; i < n; i++) {
		x[i] = random_value();
		y[i] = -1;                                  /* touch y before timing */
	}

	double best = 1e30;
	for (int r = 0; r < reps; r++) {
		double start = now();
		if (scalar)
			gemv_scalar(n, A, x, y);
		else
			gemv_rvv(n, A, x, y);
		double time = now() - start;
		if (time < best)
			best = time;
	}

	/* bytes: read A (x and y are small); flops: one multiply and one add per element of A */
	printf("%s %d %.9f %.2f %.2f %s\n", label ? label : kernel, n, best,
	       1.0 * n * n * sizeof(elem_t) / best / 1e9, 2.0 * n * n / best / 1e9,
	       check(n, A, x, y) ? "OK" : "WRONG");
	free(A); free(x); free(y);
	return 0;
}
