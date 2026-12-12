/*
 * vector_add.c - the only file you edit (vector_add_rvv; vector_add_scalar is
 * the reference and stays the same).
 *
 * Compute c[i] = a[i] + b[i] for vectors of n elements.
 *
 * Write vector_add_rvv with RVV intrinsics for fp64 (-DFP64) and fp32
 * (-DFP32), chosen at build time (see the README). fp16 (-DFP16) is optional
 * (bonus): a type you leave empty prints WRONG and the plot skips it. One
 * vector register per operand (LMUL = 1, m1). n can be any value: it is not a
 * multiple of the number of elements in a register.
 *
 * Hint: strip-mining, the loop is already written: at every step
 *       __riscv_vsetvl_e32m1(n - i) returns vl, how many elements this step
 *       processes (at most VLEN / 32). Write the body of the loop with
 *       __riscv_vle32_v_f32m1    load vl floats
 *       __riscv_vfadd_vv_f32m1   add two vectors
 *       __riscv_vse32_v_f32m1    store vl floats
 *       fp64, fp16 (optional): the same intrinsics with 64 or 16 in place of
 *       32 (e64 and f64, e16 and f16), VLEN / 64 or VLEN / 16 elements per
 *       register.
 *
 * Types: a vector register is a C variable of type v<type><bits><LMUL>_t,
 *       declared like any other variable; vl is a size_t:
 *           size_t vl = __riscv_vsetvl_e32m1(n - i);
 *           vfloat32m1_t va = __riscv_vle32_v_f32m1(&a[i], vl);
 *       vfloat64m1_t   fp64 elements, one register (m1)
 *       vfloat32m1_t   fp32 elements, one register (m1)
 *       vfloat16m1_t   fp16 elements, one register (m1)
 *       The type and the intrinsic go together: an intrinsic ending in _f32m1
 *       takes and returns vfloat32m1_t.
 */
#include <riscv_vector.h>

/* element type, chosen at build time */
#if defined(FP64)
typedef double   elem_t;
#elif defined(FP32)
typedef float    elem_t;
#elif defined(FP16)
typedef _Float16 elem_t;
#else
#error "build with -DFP64, -DFP32 or -DFP16"
#endif

/* reference: one element per iteration. Do not change this function. */
void vector_add_scalar(int n, const elem_t *a, const elem_t *b, elem_t *c)
{
	for (int i = 0; i < n; i++)
		c[i] = a[i] + b[i];
}

#if defined(FP64)

/* Exercise 1, fp64: vector add with RVV intrinsics (e64, m1) */
/* solution: vl elements per iteration; the last iteration takes
 * the elements left (vl < VLEN / 64), so no scalar loop is needed for the tail. */
void vector_add_rvv(int n, const double *a, const double *b, double *c)
{
	size_t vl;
	for (int i = 0; i < n; i += vl) {
		vl = __riscv_vsetvl_e64m1(n - i);                       /* elements of this step */
		vfloat64m1_t va = __riscv_vle64_v_f64m1(&a[i], vl);
		vfloat64m1_t vb = __riscv_vle64_v_f64m1(&b[i], vl);
		vfloat64m1_t vc = __riscv_vfadd_vv_f64m1(va, vb, vl);
		__riscv_vse64_v_f64m1(&c[i], vc, vl);
	}
}

#elif defined(FP32)

/* Exercise 1, fp32: vector add with RVV intrinsics (e32, m1) */
/* solution: vl elements per iteration; the last iteration takes
 * the elements left (vl < VLEN / 32), so no scalar loop is needed for the tail. */
void vector_add_rvv(int n, const float *a, const float *b, float *c)
{
	size_t vl;
	for (int i = 0; i < n; i += vl) {
		vl = __riscv_vsetvl_e32m1(n - i);                       /* elements of this step */
		vfloat32m1_t va = __riscv_vle32_v_f32m1(&a[i], vl);
		vfloat32m1_t vb = __riscv_vle32_v_f32m1(&b[i], vl);
		vfloat32m1_t vc = __riscv_vfadd_vv_f32m1(va, vb, vl);
		__riscv_vse32_v_f32m1(&c[i], vc, vl);
	}
}

#elif defined(FP16)

/* Exercise 1, fp16 (optional): vector add with RVV intrinsics (e16, m1) */
/* solution: vl fp16 elements per iteration */
void vector_add_rvv(int n, const _Float16 *a, const _Float16 *b, _Float16 *c)
{
	size_t vl;
	for (int i = 0; i < n; i += vl) {
		vl = __riscv_vsetvl_e16m1(n - i);                       /* elements of this step */
		vfloat16m1_t va = __riscv_vle16_v_f16m1(&a[i], vl);
		vfloat16m1_t vb = __riscv_vle16_v_f16m1(&b[i], vl);
		vfloat16m1_t vc = __riscv_vfadd_vv_f16m1(va, vb, vl);
		__riscv_vse16_v_f16m1(&c[i], vc, vl);
	}
}

#endif
