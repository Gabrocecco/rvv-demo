/*
 * gemv.c - the only file you edit (gemv_rvv; gemv_scalar is the reference and
 * stays the same).
 *
 * Compute y = A * x for an n x n matrix, stored by rows:
 *     A[i*n + j]    x[j]    y[i]
 * Every y[i] is the dot product of row i of A with x.
 *
 * Write gemv_rvv with RVV intrinsics three times, one per element type, chosen
 * at build time (see the README): fp64 (-DFP64), fp32 (-DFP32), fp16
 * (-DFP16: A and x in fp16, sums and y in fp32). Always LMUL = 1 (m1), as in
 * Exercise 2. n can be any value.
 *
 * Hint: for each row, the same scheme of Exercise 2 (vector_avg): a vector of
 *       partial sums, a strip-mining loop over j, one reduction at the end.
 *       __riscv_vfmacc_vv_f32m1_tu   vsum += va * vx (multiply-add), elements
 *                                    beyond vl unchanged
 *       fp64: the same with 64 in place of 32 (e64, m1).
 *       fp16: as in Exercise 2, fp16 data with m1, fp32 sums with m2:
 *       __riscv_vfwmacc_vv_f32m2_tu  vsum (fp32, m2) += va * vx (fp16, m1)
 *
 * Types: as in Exercise 2:
 *       fp64  va, vx, vsum: vfloat64m1_t
 *       fp32  va, vx, vsum: vfloat32m1_t
 *       fp16  va, vx: vfloat16m1_t; vsum: vfloat32m2_t; reduction start value
 *             and result: vfloat32m1_t
 */
#include <riscv_vector.h>

/* element type, chosen at build time: data (elem_t) and sums, results (sum_t) */
#if defined(FP64)
typedef double   elem_t;
typedef double   sum_t;
#elif defined(FP32)
typedef float    elem_t;
typedef float    sum_t;
#elif defined(FP16)
typedef _Float16 elem_t;
typedef float    sum_t;                         /* fp16 data, fp32 sums */
#else
#error "build with -DFP64, -DFP32 or -DFP16"
#endif

/* reference: one row at a time, one element per iteration. Do not change this function. */
void gemv_scalar(int n, const elem_t *A, const elem_t *x, sum_t *y)
{
	for (int i = 0; i < n; i++) {
		sum_t sum = 0;
		for (int j = 0; j < n; j++)
			sum += (sum_t)A[i*n + j] * (sum_t)x[j];
		y[i] = sum;
	}
}

#if defined(FP64)

/* Exercise 3, fp64: matrix-vector product with RVV intrinsics (e64, m1) */
void gemv_rvv(int n, const double *A, const double *x, double *y)
{
	/* your code here */
}

#elif defined(FP32)

/* Exercise 3, fp32: matrix-vector product with RVV intrinsics (e32, m1) */
void gemv_rvv(int n, const float *A, const float *x, float *y)
{
	/* your code here */
}

#elif defined(FP16)

/* Exercise 3, fp16: matrix-vector product with RVV intrinsics (e16, m1 data, e32, m2 sums) */
void gemv_rvv(int n, const _Float16 *A, const _Float16 *x, float *y)
{
	/* your code here */
}

#endif
