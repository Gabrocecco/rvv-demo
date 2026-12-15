/*
 * dot.c - the only file you edit (dot_rvv; dot_scalar is the reference and
 * stays the same).
 *
 * Compute the dot product of two vectors of n elements:
 *     a[0]*b[0] + a[1]*b[1] + ... + a[n-1]*b[n-1]
 *
 * Write dot_rvv with RVV intrinsics twice, one per element type, chosen at
 * build time (see the README): fp64 (-DFP64) and fp32 (-DFP32). Always
 * LMUL = 1 (m1): one vector register per operand. n can be any value.
 *
 * Hint: the partial sums and the strip-mining loop are already written:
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
		vfloat64m1_t va = __riscv_vle64_v_f64m1(a, vl);                      /* va = load vl elements of a */
		vfloat64m1_t vb = __riscv_vle64_v_f64m1(b, vl);                      /* vb = load vl elements of b */
		vsum = __riscv_vfmacc_vv_f64m1_tu(vsum, va, vb, vl);                 /* vsum += va * vb (_tu: elements >= vl unchanged) */
	}

	vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);                     /* vzero = vlmax zeros (start value of the reduction) */
	vfloat64m1_t vtotal = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);  /* vtotal[0] = 0 + vsum[0] + ... + vsum[vlmax-1] */
	return __riscv_vfmv_f_s_f64m1_f64(vtotal);                                   /* return element 0 of vtotal, as a double */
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
		vfloat32m1_t va = __riscv_vle32_v_f32m1(a, vl);                      /* va = load vl elements of a */
		vfloat32m1_t vb = __riscv_vle32_v_f32m1(b, vl);                      /* vb = load vl elements of b */
		vsum = __riscv_vfmacc_vv_f32m1_tu(vsum, va, vb, vl);                 /* vsum += va * vb (_tu: elements >= vl unchanged) */
	}

	vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);                    /* vzero = vlmax zeros (start value of the reduction) */
	vfloat32m1_t vtotal = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);  /* vtotal[0] = 0 + vsum[0] + ... + vsum[vlmax-1] */
	return __riscv_vfmv_f_s_f32m1_f32(vtotal);                                   /* return element 0 of vtotal, as a float */
}

#endif
