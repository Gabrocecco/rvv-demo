/*
 * matmul.c - the only file you edit (matmul_rvv; matmul_scalar is the
 * reference and stays the same).
 *
 * Compute C = A * B for n x n matrices. A and C are stored by rows, B is
 * stored by COLUMNS:
 *     A(i,k) = A[i*n + k]    B(k,j) = B[j*n + k]    C(i,j) = C[i*n + j]
 * So C(i,j) is the dot product of row i of A and column j of B, and both are
 * read at consecutive addresses (k = 0, 1, 2, ...).
 *
 * Write matmul_rvv with RVV intrinsics three times, one per element type,
 * chosen at build time (see the README): fp64 (-DFP64), fp32 (-DFP32), fp16
 * (-DFP16: A and B in fp16, sums and C in fp32). Always LMUL = 1 (m1), as in
 * Exercise 2. n can be any value.
 *
 * Hint: for each (i, j), the dot product of Exercise 2, as in Exercise 3:
 *       a vector of partial sums, a strip-mining loop over k with
 *       __riscv_vfmacc_vv_f32m1_tu, one reduction at the end. fp64 and fp16
 *       as in Exercise 3.
 *
 * Types: as in Exercise 3:
 *       fp64  va, vb, vsum: vfloat64m1_t
 *       fp32  va, vb, vsum: vfloat32m1_t
 *       fp16  va, vb: vfloat16m1_t; vsum: vfloat32m2_t; reduction start value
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

/* reference: i, j, k. Do not change this function. */
void matmul_scalar(int n, const elem_t *A, const elem_t *B, sum_t *C)
{
	for (int i = 0; i < n; i++)
		for (int j = 0; j < n; j++) {
			sum_t sum = 0;
			for (int k = 0; k < n; k++)
				sum += (sum_t)A[i*n + k] * (sum_t)B[j*n + k];   /* row i of A, column j of B */
			C[i*n + j] = sum;
		}
}

#if defined(FP64)

/* Exercise 4, fp64: matrix multiplication with RVV intrinsics (e64, m1) */
void matmul_rvv(int n, const double *A, const double *B, double *C)
{
	/* your code here */
}

#elif defined(FP32)

/* Exercise 4, fp32: matrix multiplication with RVV intrinsics (e32, m1) */
void matmul_rvv(int n, const float *A, const float *B, float *C)
{
	/* your code here */
}

#elif defined(FP16)

/* Exercise 4, fp16: matrix multiplication with RVV intrinsics (e16, m1 data, e32, m2 sums) */
void matmul_rvv(int n, const _Float16 *A, const _Float16 *B, float *C)
{
	/* your code here */
}

#endif
