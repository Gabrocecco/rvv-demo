/*
 * vector_avg.c - the only file you edit (vector_avg_rvv; vector_avg_scalar is
 * the reference and stays the same).
 *
 * Compute the average of a vector of n elements: (a[0] + ... + a[n-1]) / n.
 *
 * Write vector_avg_rvv with RVV intrinsics three times, one per element type,
 * chosen at build time (see the README): fp64 (-DFP64), fp32 (-DFP32), fp16
 * (-DFP16). Always LMUL = 1 (m1): one vector register per operand (in fp16
 * the fp32 sums are a pair of registers, m2, see below). n can be any value.
 *
 * Hint: keep a vector of partial sums, vsum, with one sum per element of the
 *       register. In the strip-mining loop add each chunk of a to vsum:
 *       __riscv_vfadd_vv_f32m1_tu   add; the _tu ("tail undisturbed") form
 *                                   leaves the elements beyond vl unchanged,
 *                                   so the last, shorter step does not erase
 *                                   the partial sums there.
 *       After the loop, add the elements of vsum together (reduction) once:
 *       __riscv_vfmv_v_f_f32m1             fill a vector with a value (0)
 *       __riscv_vfredusum_vs_f32m1_f32m1   sum of the elements -> element 0
 *       __riscv_vfmv_f_s_f32m1_f32         element 0 -> float
 *       fp64: the same with 64 in place of 32 (e64, m1).
 *       fp16: a sum of many fp16 values overflows (max 65504) and stalls, so
 *       the partial sums are fp32 (the result is a float). An fp32 register
 *       holds half the elements of an fp16 one: load the fp16 data with m1
 *       and sum into a group of 2 fp32 registers (m2), same number of elements:
 *       __riscv_vsetvl_e16m1                vl of the fp16 data (m1)
 *       __riscv_vfwadd_wv_f32m2_tu          vsum (fp32, m2) += va (fp16, m1)
 *       __riscv_vfredusum_vs_f32m2_f32m1    reduction of the m2 group
 *
 * Types: as in Exercise 1 (vfloat64m1_t, vfloat32m1_t, vfloat16m1_t; vl is a
 *       size_t). vsum has the type of the data, filled with zeros once, with
 *       the number of elements of a whole register:
 *           size_t vlmax = __riscv_vsetvlmax_e32m1();
 *           vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
 *       fp16: the data are vfloat16m1_t, the partial sums are fp32 in a group
 *       of 2 registers, the reduction start value and result one register:
 *       vfloat16m1_t   va, the fp16 data (m1)
 *       vfloat32m2_t   vsum, the fp32 partial sums (m2), vlmax from
 *                      __riscv_vsetvlmax_e32m2()
 *       vfloat32m1_t   start value (zeros) and result of the reduction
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
sum_t vector_avg_scalar(int n, const elem_t *a)
{
	sum_t sum = 0;
	for (int i = 0; i < n; i++)
		sum += a[i];
	return sum / n;
}

#if defined(FP64)

/* Exercise 2, fp64: vector average with RVV intrinsics (e64, m1) */
/* solution: VLEN / 64 partial sums in one register, reduced to a
 * single double only at the end (one reduction, not one per step). */
double vector_avg_rvv(int n, const double *a)
{
	size_t vlmax = __riscv_vsetvlmax_e64m1();                   /* elements in a register */
	vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);    /* partial sums = 0 */

	size_t vl;
	for (int i = 0; i < n; i += vl) {
		vl = __riscv_vsetvl_e64m1(n - i);
		vfloat64m1_t va = __riscv_vle64_v_f64m1(&a[i], vl);
		vsum = __riscv_vfadd_vv_f64m1_tu(vsum, vsum, va, vl);   /* elements >= vl unchanged */
	}

	/* reduction: total = 0 + vsum[0] + ... + vsum[vlmax-1] */
	vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
	vfloat64m1_t vtotal = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
	double sum = __riscv_vfmv_f_s_f64m1_f64(vtotal);
	return sum / n;
}

#elif defined(FP32)

/* Exercise 2, fp32: vector average with RVV intrinsics (e32, m1) */
/* solution: VLEN / 32 partial sums in one register, reduced to a
 * single float only at the end (one reduction, not one per step). */
float vector_avg_rvv(int n, const float *a)
{
	size_t vlmax = __riscv_vsetvlmax_e32m1();                   /* elements in a register */
	vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);    /* partial sums = 0 */

	size_t vl;
	for (int i = 0; i < n; i += vl) {
		vl = __riscv_vsetvl_e32m1(n - i);
		vfloat32m1_t va = __riscv_vle32_v_f32m1(&a[i], vl);
		vsum = __riscv_vfadd_vv_f32m1_tu(vsum, vsum, va, vl);   /* elements >= vl unchanged */
	}

	/* reduction: total = 0 + vsum[0] + ... + vsum[vlmax-1] */
	vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
	vfloat32m1_t vtotal = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
	float sum = __riscv_vfmv_f_s_f32m1_f32(vtotal);
	return sum / n;
}

#elif defined(FP16)

/* Exercise 2, fp16: vector average with RVV intrinsics (e16, m1 data, e32, m2 sums) */
/* solution: fp32 partial sums in a register group of 2 (m2), widening add of the fp16 chunks */
float vector_avg_rvv(int n, const _Float16 *a)
{
	size_t vlmax = __riscv_vsetvlmax_e32m2();                   /* = vsetvlmax_e16m1 */
	vfloat32m2_t vsum = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);    /* partial sums = 0 */

	size_t vl;
	for (int i = 0; i < n; i += vl) {
		vl = __riscv_vsetvl_e16m1(n - i);
		vfloat16m1_t va = __riscv_vle16_v_f16m1(&a[i], vl);
		vsum = __riscv_vfwadd_wv_f32m2_tu(vsum, vsum, va, vl);  /* vsum += (fp32) va, elements >= vl unchanged */
	}

	/* reduction: total = 0 + vsum[0] + ... + vsum[vlmax-1] */
	vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvlmax_e32m1());
	vfloat32m1_t vtotal = __riscv_vfredusum_vs_f32m2_f32m1(vsum, vzero, vlmax);
	float sum = __riscv_vfmv_f_s_f32m1_f32(vtotal);
	return sum / n;
}

#endif
