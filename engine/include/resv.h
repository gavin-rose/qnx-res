/*
 * resv: a small, dependency-free echo state network (reservoir computing) engine.
 *
 * Portable C11 with no OS calls and no global state. It builds on the dev host
 * for testing and with qcc for QNX. Instances are independent; an instance is
 * not thread-safe, so a caller that shares one between threads must lock it.
 *
 * State update (leaky-integrator ESN):
 *     x[t] = (1 - a) * x[t-1] + a * f(W x[t-1] + W_in u[t] + b)
 * Readout:
 *     y[t] = W_out z[t],   z[t] = [1, u[t], x[t]]
 */
#ifndef RESV_H
#define RESV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef double resv_real;

typedef enum {
    RESV_OK = 0,
    RESV_EINVAL,     /* bad configuration or argument */
    RESV_ENOMEM,
    RESV_ESTATE,     /* call not valid in the current state (e.g. predict before train) */
    RESV_ENUMERIC    /* solve failed (matrix not positive definite) */
} resv_status;

typedef enum {
    RESV_TOPO_RANDOM = 0,   /* Erdos-Renyi sparse random matrix */
    RESV_TOPO_RING,         /* simple cycle reservoir: x[i] <- x[i-1] */
    RESV_TOPO_SMALL_WORLD   /* Watts-Strogatz ring lattice with rewiring */
} resv_topology;

typedef enum {
    RESV_ACT_TANH = 0,
    RESV_ACT_SIGMOID,
    RESV_ACT_LINEAR
} resv_activation;

typedef enum {
    RESV_READOUT_RIDGE = 0, /* batch ridge regression, solved at train_finish */
    RESV_READOUT_RLS        /* online recursive least squares, updated per sample */
} resv_readout;

typedef struct {
    uint32_t n_inputs;
    uint32_t n_outputs;
    uint32_t size;              /* reservoir units N */

    resv_topology topology;
    double spectral_radius;     /* target |lambda_max| of W after scaling */
    double sparsity;            /* fraction of zero recurrent weights, [0,1) */
    double rewire_prob;         /* small-world only */
    double leak_rate;           /* a in (0,1]; with leak_min > 0 this is the fastest unit's rate */
    double leak_min;            /* > 0: per-unit leak rates spread log-uniformly over
                                 * [leak_min, leak_rate], giving memory on many time scales */
    double input_scaling;
    double bias_scaling;
    resv_activation activation;

    resv_readout readout;
    double ridge_lambda;        /* ridge regularization */
    double rls_forget;          /* RLS forgetting factor, (0,1] */
    double rls_delta;           /* RLS initial P = I / delta */
    uint32_t washout;           /* samples ignored at the start of training */
    uint32_t train_stride;      /* accumulate every k-th training sample (0/1 = all) */

    uint64_t seed;
} resv_config;

typedef struct {
    uint64_t steps;             /* total state updates */
    uint64_t train_samples;     /* samples that contributed to the readout */
    uint32_t nnz;               /* non-zero recurrent weights */
    double   spectral_radius_raw; /* estimated before scaling */
    size_t   memory_bytes;      /* heap owned by the instance */
} resv_info;

typedef struct resv resv;

void        resv_config_default(resv_config *cfg);
resv_status resv_config_validate(const resv_config *cfg);
const char *resv_status_str(resv_status s);

resv_status resv_create(const resv_config *cfg, resv **out);
void        resv_destroy(resv *r);

/* Zero the reservoir state (weights and readout are kept). */
void        resv_reset_state(resv *r);

/* Advance the reservoir by one input sample u[n_inputs]. */
void        resv_step(resv *r, const resv_real *u);

/* Training. train_add steps the reservoir with u and pairs the resulting state
 * with target[n_outputs]; the first `washout` calls after train_begin only step. */
resv_status resv_train_begin(resv *r);
resv_status resv_train_add(resv *r, const resv_real *u, const resv_real *target);
resv_status resv_train_finish(resv *r);

/* Readout of the current state (call after resv_step). y[n_outputs]. */
resv_status resv_predict(const resv *r, resv_real *y);

/* Readout weights: n_outputs x (1 + n_inputs + size), row-major, as used by
 * y = W_out [1, u, x]. Everything else is regenerated from the config's seed,
 * so (config, readout) is a complete model. */
size_t      resv_readout_len(const resv *r);
resv_status resv_get_readout(const resv *r, resv_real *w);
resv_status resv_set_readout(resv *r, const resv_real *w);

/* Convenience: step then predict. */
resv_status resv_run(resv *r, const resv_real *u, resv_real *y);

const resv_real   *resv_state(const resv *r);     /* N values */
const resv_config *resv_get_config(const resv *r);
void               resv_get_info(const resv *r, resv_info *info);
int                resv_is_trained(const resv *r);

/* Error metrics over n samples of dimension 1 (stride lets you pick a column). */
double resv_rmse(const resv_real *pred, const resv_real *truth, size_t n, size_t stride);
double resv_nrmse(const resv_real *pred, const resv_real *truth, size_t n, size_t stride);

#ifdef __cplusplus
}
#endif
#endif /* RESV_H */
