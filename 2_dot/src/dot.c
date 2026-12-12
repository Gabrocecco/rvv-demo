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
/* solution: VLEN / 64 partial sums in one register, reduced to a
 * single double only at the end (one reduction, not one per step). */
double dot_rvv(int n, const double *a, const double *b)
{
	size_t vlmax = __riscv_vsetvlmax_e64m1();                   /* elements in a register */
	vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);    /* partial sums = 0 */

	size_t vl;
	for (size_t left = n; left > 0; left -= vl, a += vl, b += vl) {   /* left: elements still to do */
		vl = __riscv_vsetvl_e64m1(left);
		vfloat64m1_t va = __riscv_vle64_v_f64m1(a, vl);
		vfloat64m1_t vb = __riscv_vle64_v_f64m1(b, vl);
		vsum = __riscv_vfmacc_vv_f64m1_tu(vsum, va, vb, vl);    /* vsum += va * vb, elements >= vl unchanged */
	}

	/* reduction: 0 + vsum[0] + ... + vsum[vlmax-1] */
	vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
	vfloat64m1_t vtotal = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
	return __riscv_vfmv_f_s_f64m1_f64(vtotal);
}

#elif defined(FP32)

/* Exercise 2, fp32: dot product with RVV intrinsics (e32, m1) */
/* solution: VLEN / 32 partial sums in one register, reduced to a
 * single float only at the end (one reduction, not one per step). */
float dot_rvv(int n, const float *a, const float *b)
{
	size_t vlmax = __riscv_vsetvlmax_e32m1();                   /* elements in a register */
	vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);    /* partial sums = 0 */

	size_t vl;
	for (size_t left = n; left > 0; left -= vl, a += vl, b += vl) {   /* left: elements still to do */
		vl = __riscv_vsetvl_e32m1(left);
		vfloat32m1_t va = __riscv_vle32_v_f32m1(a, vl);
		vfloat32m1_t vb = __riscv_vle32_v_f32m1(b, vl);
		vsum = __riscv_vfmacc_vv_f32m1_tu(vsum, va, vb, vl);    /* vsum += va * vb, elements >= vl unchanged */
	}

	/* reduction: 0 + vsum[0] + ... + vsum[vlmax-1] */
	vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
	vfloat32m1_t vtotal = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
	return __riscv_vfmv_f_s_f32m1_f32(vtotal);
}

#elif defined(FP16)

/* Exercise 2, fp16 (optional): dot product with RVV intrinsics (e16, m1 data, e32, m2 sums) */
/* solution: fp32 partial sums in a register group of 2 (m2), widening multiply-add of the fp16 chunks */
float dot_rvv(int n, const _Float16 *a, const _Float16 *b)
{
	size_t vlmax = __riscv_vsetvlmax_e32m2();                   /* = vsetvlmax_e16m1 */
	vfloat32m2_t vsum = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);    /* partial sums = 0 */

	size_t vl;
	for (size_t left = n; left > 0; left -= vl, a += vl, b += vl) {   /* left: elements still to do */
		vl = __riscv_vsetvl_e16m1(left);
		vfloat16m1_t va = __riscv_vle16_v_f16m1(a, vl);
		vfloat16m1_t vb = __riscv_vle16_v_f16m1(b, vl);
		vsum = __riscv_vfwmacc_vv_f32m2_tu(vsum, va, vb, vl);   /* vsum += (fp32) va * vb, elements >= vl unchanged */
	}

	/* reduction of the m2 group: start value and result in one register (m1) */
	vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvlmax_e32m1());
	vfloat32m1_t vtotal = __riscv_vfredusum_vs_f32m2_f32m1(vsum, vzero, vlmax);
	return __riscv_vfmv_f_s_f32m1_f32(vtotal);
}

#endif
