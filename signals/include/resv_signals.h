/*
 * resv_signals: deterministic benchmark signals shared by the demos, the
 * benchmark, and the tests. Independent of the engine.
 */
#ifndef RESV_SIGNALS_H
#define RESV_SIGNALS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Mackey-Glass delay differential equation
 *   dx/dt = 0.2 x(t-tau) / (1 + x(t-tau)^10) - 0.1 x(t)
 * integrated with RK4 at dt = 0.1 and sampled every `sample_dt` time units.
 * tau = 17 is the standard mildly chaotic setting. Returns 0, or -1 on bad args. */
int resv_sig_mackey_glass(double *out, size_t n, double tau, double sample_dt);

/* Lorenz system (sigma 10, rho 28, beta 8/3) integrated with RK4 at dt 0.005
 * and sampled every `sample_dt`; out holds n rows of (x, y, z). */
int resv_sig_lorenz(double *xyz, size_t n, double sample_dt);

/* Rescale v[0..n) in place to zero mean and unit variance; returns via mean/std. */
void resv_sig_standardize(double *v, size_t n, size_t stride, double *mean, double *std);

#ifdef __cplusplus
}
#endif
#endif
