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
 * Write matmul_rvv with RVV intrinsics for fp64 (-DFP64) and fp32 (-DFP32),
 * chosen at build time (see the README). fp16 (-DFP16: A and B in fp16, sums
 * and C in fp32) is optional (bonus): a type you leave empty prints WRONG and
 * the plot skips it. Always LMUL = 1 (m1), as in Exercise 2. n can be any
 * value.
 *
 * Hint: fp64 and fp32 already have the loops, vsum and vl: write the
 *       body of the inner loop and the reduction of each C(i,j).
 *       For each (i, j), the dot product of Exercise 2, as in Exercise 3:
 *       a vector of partial sums, a strip-mining loop over k with
 *       __riscv_vfmacc_vv_f32m1_tu, one reduction at the end. fp64 and fp16
 *       (optional) as in Exercise 3.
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
	size_t vlmax = __riscv_vsetvlmax_e64m1();                   /* elements in a register */

	for (int i = 0; i < n; i++)
		for (int j = 0; j < n; j++) {
			vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);    /* partial sums of C(i,j) = 0 */

			const double *a = &A[i*n];                /* row i of A */
			const double *b = &B[j*n];                /* column j of B */
			size_t vl;
			for (size_t left = n; left > 0; left -= vl, a += vl, b += vl) {   /* left: elements still to do */
				vl = __riscv_vsetvl_e64m1(left);
				/* your code here: load vl elements of a and of b, vsum += va * vb (_tu) */
			}

			/* your code here: reduction of vsum (start value 0), element 0 -> C[i*n + j] */
		}
}

#elif defined(FP32)

/* Exercise 4, fp32: matrix multiplication with RVV intrinsics (e32, m1) */
void matmul_rvv(int n, const float *A, const float *B, float *C)
{
	size_t vlmax = __riscv_vsetvlmax_e32m1();                   /* elements in a register */

	for (int i = 0; i < n; i++)
		for (int j = 0; j < n; j++) {
			vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);    /* partial sums of C(i,j) = 0 */

			const float *a = &A[i*n];                 /* row i of A */
			const float *b = &B[j*n];                 /* column j of B */
			size_t vl;
			for (size_t left = n; left > 0; left -= vl, a += vl, b += vl) {   /* left: elements still to do */
				vl = __riscv_vsetvl_e32m1(left);
				/* your code here: load vl elements of a and of b, vsum += va * vb (_tu) */
			}

			/* your code here: reduction of vsum (start value 0), element 0 -> C[i*n + j] */
		}
}

#elif defined(FP16)

/* Exercise 4, fp16 (optional): matrix multiplication with RVV intrinsics (e16, m1 data, e32, m2 sums) */
void matmul_rvv(int n, const _Float16 *A, const _Float16 *B, float *C)
{
	/* your code here */
}

#endif
