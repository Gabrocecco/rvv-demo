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
 * Hint: every y[i] is the dot product of Exercise 2 (row i of A and x): a
 *       vector of partial sums, a strip-mining loop over j with
 *       __riscv_vfmacc_vv_f32m1_tu, one reduction at the end of each row.
 *       fp64: the same with 64 in place of 32 (e64, m1).
 *       fp16: a sum of many fp16 values overflows (max 65504) and stalls, so
 *       the partial sums are fp32 (y is float). An fp32 register holds half
 *       the elements of an fp16 one: load the fp16 data with m1 and sum into a
 *       group of 2 fp32 registers (m2), same number of elements:
 *       __riscv_vsetvl_e16m1                vl of the fp16 data (m1)
 *       __riscv_vfwmacc_vv_f32m2_tu         vsum (fp32, m2) += va * vx (fp16,
 *                                           m1), "w": widening, the product is
 *                                           computed and added in fp32
 *       __riscv_vfredusum_vs_f32m2_f32m1    reduction of the m2 group; start
 *                                           value and result in one register
 *
 * Types: as in Exercise 2:
 *       fp64  va, vx, vsum: vfloat64m1_t
 *       fp32  va, vx, vsum: vfloat32m1_t
 *       fp16  va, vx: vfloat16m1_t; vsum: vfloat32m2_t, vlmax from
 *             __riscv_vsetvlmax_e32m2() (= __riscv_vsetvlmax_e16m1());
 *             reduction start value (zeros) and result: vfloat32m1_t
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
