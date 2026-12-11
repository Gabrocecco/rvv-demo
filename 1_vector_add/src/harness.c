/*
 * harness.c - timing and checking of the vector add. Do not edit.
 *
 * Usage:   ./vector_add [-n=N] [-kernel=K] [-reps=R] [-label=L]
 *   -n       number of elements of each vector (default 16777216)
 *   -kernel  rvv:     vector_add_rvv in vector_add.c (default)
 *            scalar:  vector_add_scalar in vector_add.c, the reference with one loop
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
 *   -DFP64   fp64 (double)
 *   -DFP32   fp32 (float)
 *   -DFP16   fp16 (_Float16)
 *            (RVV: -march=rv64gcv_zfh_zvfh)
 */
#if defined(FP64)
typedef double   elem_t;
#define TOL      1e-6
#elif defined(FP32)
typedef float    elem_t;
#define TOL      1e-6
#elif defined(FP16)
typedef _Float16 elem_t;
#define TOL      1e-3                           /* fp16: 11-bit mantissa */
#else
#error "build with -DFP64, -DFP32 or -DFP16"
#endif

void vector_add_scalar(int n, const elem_t *a, const elem_t *b, elem_t *c);
void vector_add_rvv(int n, const elem_t *a, const elem_t *b, elem_t *c);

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

/* Check c == a + b, element by element, against a reference in double */
int check(int n, const elem_t *a, const elem_t *b, const elem_t *c)
{
	for (int i = 0; i < n; i++) {
		double ref = (double)a[i] + b[i];
		if (fabs(c[i] - ref) > TOL * ref)
			return 0;
	}
	return 1;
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
	elem_t *c = malloc(n * sizeof(elem_t));
	for (int i = 0; i < n; i++) {
		a[i] = random_value();
		b[i] = random_value();
		c[i] = -1;                                  /* touch c before timing */
	}

	double best = 1e30;
	for (int r = 0; r < reps; r++) {
		double start = now();
		if (scalar)
			vector_add_scalar(n, a, b, c);
		else
			vector_add_rvv(n, a, b, c);
		double time = now() - start;
		if (time < best)
			best = time;
	}

	/* bytes: read a and b, write c; flops: one add per element */
	printf("%s %d %.9f %.2f %.2f %s\n", label ? label : kernel, n, best,
	       3.0 * n * sizeof(elem_t) / best / 1e9, 1.0 * n / best / 1e9,
	       check(n, a, b, c) ? "OK" : "WRONG");
	free(a); free(b); free(c);
	return 0;
}
