/*
 * gemv.c - the only file you edit (gemv_rvv; gemv_scalar is the reference and
 * stays the same).
 *
 * Compute y = A * x for an n x n matrix, stored by rows:
 *     A[i*n + j]    x[j]    y[i]
 * Every y[i] is the dot product of row i of A with x.
 *
 * Write gemv_rvv with RVV intrinsics twice, one per element type, chosen at
 * build time (see the README): fp64 (-DFP64) and fp32 (-DFP32). Always
 * LMUL = 1 (m1), as in Exercise 2. n can be any value.
 *
 * Hint: the loops, vsum and vl are already written: write the
 *       body of the inner loop and the reduction of each row.
 *       Every y[i] is the dot product of Exercise 2 (row i of A and x): a
 *       vector of partial sums, a strip-mining loop over j with
 *       __riscv_vfmacc_vv_f32m1_tu, one reduction at the end of each row.
 *       fp64: the same with 64 in place of 32 (e64, m1).
 *
 * Types: as in Exercise 2:
 *       fp64  va, vx, vsum: vfloat64m1_t
 *       fp32  va, vx, vsum: vfloat32m1_t
 */
#include <riscv_vector.h>

/* element type, chosen at build time: data (elem_t) and sums, results (sum_t) */
#if defined(FP64)
typedef double   elem_t;
typedef double   sum_t;
#elif defined(FP32)
typedef float    elem_t;
typedef float    sum_t;
#else
#error "build with -DFP64 or -DFP32"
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
/* solution: for each row, the dot product with x as in Exercise 2
 * (partial sums in one register, one reduction per row). */
void gemv_rvv(int n, const double *A, const double *x, double *y)
{
	size_t vlmax = __riscv_vsetvlmax_e64m1();
	vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);                             /* vzero = vlmax zeros (start value of the reduction) */

	for (int i = 0; i < n; i++) {
		vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);   /* partial sums of row i */

		const double *a = &A[i*n];                /* row i of A */
		const double *xp = x;                     /* x, from element 0 */
		size_t vl;
		for (size_t left = n; left > 0; left -= vl, a += vl, xp += vl) {   /* left: elements still to do */
			vl = __riscv_vsetvl_e64m1(left);
			vfloat64m1_t va = __riscv_vle64_v_f64m1(a, vl);                      /* va = load vl elements of a */
			vfloat64m1_t vx = __riscv_vle64_v_f64m1(xp, vl);                     /* vx = load vl elements of xp */
			vsum = __riscv_vfmacc_vv_f64m1_tu(vsum, va, vx, vl);                 /* vsum += va * vx (_tu: elements >= vl unchanged) */
		}

		vfloat64m1_t vtotal = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);  /* vtotal[0] = 0 + vsum[0] + ... + vsum[vlmax-1] */
		y[i] = __riscv_vfmv_f_s_f64m1_f64(vtotal);                                   /* y[i] = element 0 of vtotal */
	}
}

#elif defined(FP32)

/* Exercise 3, fp32: matrix-vector product with RVV intrinsics (e32, m1) */
/* solution: for each row, the dot product with x as in Exercise 2
 * (partial sums in one register, one reduction per row). */
void gemv_rvv(int n, const float *A, const float *x, float *y)
{
	size_t vlmax = __riscv_vsetvlmax_e32m1();
	vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);                            /* vzero = vlmax zeros (start value of the reduction) */

	for (int i = 0; i < n; i++) {
		vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);   /* partial sums of row i */

		const float *a = &A[i*n];                 /* row i of A */
		const float *xp = x;                      /* x, from element 0 */
		size_t vl;
		for (size_t left = n; left > 0; left -= vl, a += vl, xp += vl) {   /* left: elements still to do */
			vl = __riscv_vsetvl_e32m1(left);
			vfloat32m1_t va = __riscv_vle32_v_f32m1(a, vl);                      /* va = load vl elements of a */
			vfloat32m1_t vx = __riscv_vle32_v_f32m1(xp, vl);                     /* vx = load vl elements of xp */
			vsum = __riscv_vfmacc_vv_f32m1_tu(vsum, va, vx, vl);                 /* vsum += va * vx (_tu: elements >= vl unchanged) */
		}

		vfloat32m1_t vtotal = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);  /* vtotal[0] = 0 + vsum[0] + ... + vsum[vlmax-1] */
		y[i] = __riscv_vfmv_f_s_f32m1_f32(vtotal);                                   /* y[i] = element 0 of vtotal */
	}
}

#endif
