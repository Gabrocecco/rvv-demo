/*
 * dot.c - the only file you edit (dot_rvv; dot_scalar is the reference and
 * stays the same).
 *
 * Compute the dot product of two vectors of n elements:
 *     a[0]*b[0] + a[1]*b[1] + ... + a[n-1]*b[n-1]
 *
 * Write dot_rvv with RVV intrinsics for fp64 (-DFP64) and fp32 (-DFP32),
 * chosen at build time (see the README). fp16 (-DFP16) is optional (bonus,
 * see the end of this comment). Always LMUL = 1 (m1): one vector register per
 * operand. n can be any value.
 *
 * Hint: fp64 and fp32 already have the partial sums and the strip-mining loop:
 *       write the body of the loop and the reduction. vsum is a vector of
 *       partial sums, one per element of the register. In the loop add the
 *       products of each chunk of a and b to vsum:
 *       __riscv_vfmacc_vv_f32m1_tu   vsum += va * vb (multiply-add); the _tu
 *                                    ("tail undisturbed") form leaves the
 *                                    elements of vsum beyond vl unchanged, so
 *                                    the last, shorter step does not erase the
 *                                    partial sums there
 *       After the loop, add the elements of vsum together (reduction) once:
 *       __riscv_vfmv_v_f_f32m1             fill a vector with a value (0)
 *       __riscv_vfredusum_vs_f32m1_f32m1   start value (element 0 of the second
 *                                          operand) + all the elements of the
 *                                          first -> element 0 of the result
 *       __riscv_vfmv_f_s_f32m1_f32         element 0 -> float
 *       fp64: the same with 64 in place of 32 (e64, m1).
 *
 * Types: as in Exercise 1 (vfloat64m1_t, vfloat32m1_t; vl is a size_t). vsum
 *       has the type of the data, filled with zeros once, with the number of
 *       elements of a whole register:
 *           size_t vlmax = __riscv_vsetvlmax_e32m1();
 *           vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
 *
 * fp16 (optional): fp16 data, fp32 sums (the fp16 version of Exercise 3, see
 *       the hint in 3_gemv/src/gemv.c). A type you leave empty prints WRONG
 *       and the plot skips it.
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

/* reference: one element per iteration. Do not change this function. */
sum_t dot_scalar(int n, const elem_t *a, const elem_t *b)
{
	sum_t sum = 0;
	for (int i = 0; i < n; i++)
		sum += (sum_t)a[i] * (sum_t)b[i];
	return sum;
}

#if defined(FP64)

/* Exercise 2, fp64: dot product with RVV intrinsics (e64, m1) */
double dot_rvv(int n, const double *a, const double *b)
{
	size_t vlmax = __riscv_vsetvlmax_e64m1();                   /* elements in a register */
	vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);    /* partial sums = 0 */

	size_t vl;
	for (size_t left = n; left > 0; left -= vl, a += vl, b += vl) {   /* left: elements still to do */
		vl = __riscv_vsetvl_e64m1(left);
		/* your code here: load vl elements of a and of b, vsum += va * vb (_tu) */
	}

	/* your code here: reduction of vsum (start value 0), element 0 -> double */
	return 0;
}

#elif defined(FP32)

/* Exercise 2, fp32: dot product with RVV intrinsics (e32, m1) */
float dot_rvv(int n, const float *a, const float *b)
{
	size_t vlmax = __riscv_vsetvlmax_e32m1();                   /* elements in a register */
	vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);    /* partial sums = 0 */

	size_t vl;
	for (size_t left = n; left > 0; left -= vl, a += vl, b += vl) {   /* left: elements still to do */
		vl = __riscv_vsetvl_e32m1(left);
		/* your code here: load vl elements of a and of b, vsum += va * vb (_tu) */
	}

	/* your code here: reduction of vsum (start value 0), element 0 -> float */
	return 0;
}

#elif defined(FP16)

/* Exercise 2, fp16 (optional): dot product with RVV intrinsics (e16, m1 data, e32, m2 sums) */
float dot_rvv(int n, const _Float16 *a, const _Float16 *b)
{
	/* your code here */
	return 0;
}

#endif
