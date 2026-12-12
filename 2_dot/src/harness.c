/*
 * harness.c - timing and checking of the dot product. Do not edit.
 *
 * Usage:   ./dot [-n=N] [-kernel=K] [-reps=R] [-label=L]
 *   -n       number of elements of each vector (default 16777216)
 *   -kernel  rvv:     dot_rvv in dot.c (default)
 *            scalar:  dot_scalar in dot.c, the reference with one loop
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

sum_t dot_scalar(int n, const elem_t *a, const elem_t *b);
sum_t dot_rvv(int n, const elem_t *a, const elem_t *b);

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
 * Check dot against a reference in double. A float sum of n values is not
 * exact and its rounding depends on the order of the additions (scalar and
 * the vector kernel add in a different order). The data are in [-1, 1), so
 * the sum stays small and the rounding errors do not pile up; the error is
 * measured against the sum of |a[i] * b[i]| (the usual bound of a dot
 * product): relative tolerance 1e-6.
 */
int check(int n, const elem_t *a, const elem_t *b, sum_t dot)
{
	double ref = 0, refabs = 0;
	for (int i = 0; i < n; i++) {
		ref += (double)a[i] * b[i];
		refabs += fabs((double)a[i] * b[i]);
	}
	return fabs(dot - ref) <= 1e-6 * refabs;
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
	elem_t *b = malloc(n * sizeof(elem_t));
	for (int i = 0; i < n; i++) {
		a[i] = 2 * random_value() - 1;          /* in [-1, 1) */
		b[i] = 2 * random_value() - 1;
	}

	sum_t dot = 0;
	double best = 1e30;
	for (int r = 0; r < reps; r++) {
		double start = now();
		if (scalar)
			dot = dot_scalar(n, a, b);
		else
			dot = dot_rvv(n, a, b);
		double time = now() - start;
		if (time < best)
			best = time;
	}

	/* bytes: read a and b; flops: one multiply and one add per element */
	printf("%s %d %.9f %.2f %.2f %s\n", label ? label : kernel, n, best,
	       2.0 * n * sizeof(elem_t) / best / 1e9, 2.0 * n / best / 1e9,
	       check(n, a, b, dot) ? "OK" : "WRONG");
	free(a); free(b);
	return 0;
}
