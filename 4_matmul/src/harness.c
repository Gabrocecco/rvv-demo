/*
 * harness.c - timing and checking of the matrix multiplication. Do not edit.
 *
 * Usage:   ./matmul [-n=N] [-kernel=K] [-reps=R] [-label=L]
 *   -n       matrix size, n x n elements (default 1024)
 *   -kernel  rvv:     matmul_rvv in matmul.c (default)
 *            scalar:  matmul_scalar in matmul.c, the reference with three loops
 *   -reps    repetitions, the best time is kept (default 1)
 *   -label   name printed in the first column instead of the kernel (default:
 *            the kernel), e.g. -label=autovec for the scalar kernel of a build
 *            without -fno-tree-vectorize (the same C code, auto-vectorized by gcc)
 * Output:  kernel n seconds GFLOP/s check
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

void matmul_scalar(int n, const elem_t *A, const elem_t *B, sum_t *C);
void matmul_rvv(int n, const elem_t *A, const elem_t *B, sum_t *C);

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
 * Check C == A * B without computing A * B (which is slow):
 * for a random vector x, C*x must be equal to A*(B*x), computed in double.
 * B is stored by columns: B(k,j) = B[j*n + k]. Cost O(n^2).
 * The float rounding depends on the order of the additions: relative tolerance 1e-4.
 */
int check(int n, const elem_t *A, const elem_t *B, const sum_t *C)
{
	double *x = malloc(n * sizeof(double));
	double *y = calloc(n, sizeof(double));      /* B * x     */
	double *u = calloc(n, sizeof(double));      /* A * y     */
	double *v = calloc(n, sizeof(double));      /* C * x     */
	for (int i = 0; i < n; i++)
		x[i] = random_value();
	for (int j = 0; j < n; j++)
		for (int k = 0; k < n; k++)
			y[k] += B[j*n + k] * x[j];
	for (int i = 0; i < n; i++)
		for (int j = 0; j < n; j++) {
			u[i] += A[i*n + j] * y[j];
			v[i] += C[i*n + j] * x[j];
		}
	double err = 0, norm = 0;
	for (int i = 0; i < n; i++) {
		err  += fabs(u[i] - v[i]);
		norm += fabs(u[i]);
	}
	free(x); free(y); free(u); free(v);
	return err <= 1e-4 * norm;
}

int main(int argc, char **argv)
{
	int n = 1024, reps = 1;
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
	elem_t *B = malloc((size_t)n * n * sizeof(elem_t));
	sum_t *C = malloc((size_t)n * n * sizeof(sum_t));
	for (size_t i = 0; i < (size_t)n * n; i++) {
		A[i] = random_value();
		B[i] = random_value();
		C[i] = -1;                                  /* touch C before timing */
	}

	double best = 1e30;
	for (int r = 0; r < reps; r++) {
		double start = now();
		if (scalar)
			matmul_scalar(n, A, B, C);
		else
			matmul_rvv(n, A, B, C);
		double time = now() - start;
		if (time < best)
			best = time;
	}

	printf("%s %d %.9f %.2f %s\n", label ? label : kernel, n, best,
	       2.0 * n * n * n / best / 1e9, check(n, A, B, C) ? "OK" : "WRONG");
	free(A); free(B); free(C);
	return 0;
}
