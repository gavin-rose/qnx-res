/* resv: echo state network engine. See resv.h. */
#include "resv.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- rng ---- */
/* xoshiro256** seeded by splitmix64: small, fast, reproducible across hosts. */
typedef struct { uint64_t s[4]; } rng_t;

static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void rng_seed(rng_t *r, uint64_t seed)
{
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&seed);
}

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t rng_next(rng_t *r)
{
    uint64_t *s = r->s;
    uint64_t result = rotl(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
}

static double rng_unit(rng_t *r) { return (double)(rng_next(r) >> 11) * 0x1.0p-53; }  /* [0,1) */
static double rng_sym(rng_t *r)  { return 2.0 * rng_unit(r) - 1.0; }                   /* [-1,1) */
static uint32_t rng_below(rng_t *r, uint32_t n) { return (uint32_t)(rng_unit(r) * n); }

/* ------------------------------------------------------------- instance -- */
struct resv {
    resv_config cfg;
    uint32_t N, nin, nout, F;       /* F = 1 + nin + N readout features */

    /* recurrent weights, CSR */
    uint32_t *row_ptr, *col_idx;
    resv_real *val;
    uint32_t nnz;

    resv_real *w_in;                /* N x nin */
    resv_real *bias;                /* N */
    resv_real *x, *pre;             /* N */
    resv_real *leak;                /* N per-unit leak rates, or NULL for a uniform rate */
    resv_real *u_last;              /* nin */
    resv_real *z;                   /* F scratch */
    resv_real *w_out;               /* nout x F */

    /* training: ridge uses A (F x F, lower triangle) and B (F x nout);
     * RLS uses A as P (F x F, full) and pz as scratch. */
    resv_real *A, *B, *pz;
    int training, trained;
    uint32_t washout_left;

    uint64_t steps, train_samples, session_samples, stride_count;
    double rho_raw;
    size_t mem;
};

static void *track_calloc(resv *r, size_t n, size_t sz)
{
    void *p = calloc(n ? n : 1, sz);
    if (p) r->mem += n * sz;
    return p;
}

static void track_free(resv *r, void *p, size_t bytes)
{
    if (p) { free(p); r->mem -= bytes; }
}

/* ------------------------------------------------------------- config ---- */
void resv_config_default(resv_config *c)
{
    memset(c, 0, sizeof *c);
    c->n_inputs = 1;
    c->n_outputs = 1;
    c->size = 200;
    c->topology = RESV_TOPO_RANDOM;
    c->spectral_radius = 0.9;
    c->sparsity = 0.9;
    c->rewire_prob = 0.1;
    c->leak_rate = 0.3;
    c->input_scaling = 1.0;
    c->bias_scaling = 0.2;
    c->activation = RESV_ACT_TANH;
    c->readout = RESV_READOUT_RIDGE;
    c->ridge_lambda = 1e-6;
    c->rls_forget = 0.9999;
    c->rls_delta = 0.1;
    c->washout = 100;
    c->seed = 42;
}

resv_status resv_config_validate(const resv_config *c)
{
    if (!c) return RESV_EINVAL;
    if (c->n_inputs < 1 || c->n_outputs < 1) return RESV_EINVAL;
    if (c->size < 1 || c->size > 65536) return RESV_EINVAL;
    if ((unsigned)c->topology > RESV_TOPO_SMALL_WORLD) return RESV_EINVAL;
    if ((unsigned)c->activation > RESV_ACT_LINEAR) return RESV_EINVAL;
    if ((unsigned)c->readout > RESV_READOUT_RLS) return RESV_EINVAL;
    if (!(c->spectral_radius >= 0.0)) return RESV_EINVAL;
    if (!(c->sparsity >= 0.0 && c->sparsity < 1.0)) return RESV_EINVAL;
    if (!(c->rewire_prob >= 0.0 && c->rewire_prob <= 1.0)) return RESV_EINVAL;
    if (!(c->leak_rate > 0.0 && c->leak_rate <= 1.0)) return RESV_EINVAL;
    if (!(c->leak_min >= 0.0 && c->leak_min <= c->leak_rate)) return RESV_EINVAL;
    if (!(c->input_scaling >= 0.0) || !(c->bias_scaling >= 0.0)) return RESV_EINVAL;
    if (!(c->ridge_lambda >= 0.0)) return RESV_EINVAL;
    if (!(c->rls_forget > 0.0 && c->rls_forget <= 1.0)) return RESV_EINVAL;
    if (!(c->rls_delta > 0.0)) return RESV_EINVAL;
    return RESV_OK;
}

const char *resv_status_str(resv_status s)
{
    switch (s) {
    case RESV_OK:       return "ok";
    case RESV_EINVAL:   return "invalid argument";
    case RESV_ENOMEM:   return "out of memory";
    case RESV_ESTATE:   return "invalid state";
    case RESV_ENUMERIC: return "numerical failure";
    }
    return "unknown";
}

/* ------------------------------------------------------- matrix build ---- */
typedef struct { uint32_t *col; resv_real *val; uint32_t n, cap; } coo_t;

static int coo_push(coo_t *m, uint32_t col, resv_real v)
{
    if (m->n == m->cap) {
        uint32_t cap = m->cap ? m->cap * 2 : 1024;
        uint32_t *c = realloc(m->col, cap * sizeof *c);
        if (!c) return -1;
        m->col = c;
        resv_real *w = realloc(m->val, cap * sizeof *w);
        if (!w) return -1;
        m->val = w;
        m->cap = cap;
    }
    m->col[m->n] = col;
    m->val[m->n] = v;
    m->n++;
    return 0;
}

/* Builds W row by row into the COO buffer and row_ptr. */
static resv_status build_topology(resv *r, rng_t *rng, coo_t *m)
{
    const uint32_t N = r->N;
    const double density = 1.0 - r->cfg.sparsity;

    r->row_ptr = track_calloc(r, N + 1, sizeof *r->row_ptr);
    if (!r->row_ptr) return RESV_ENOMEM;

    switch (r->cfg.topology) {
    case RESV_TOPO_RANDOM:
        for (uint32_t i = 0; i < N; i++) {
            r->row_ptr[i] = m->n;
            for (uint32_t j = 0; j < N; j++)
                if (rng_unit(rng) < density && coo_push(m, j, rng_sym(rng)))
                    return RESV_ENOMEM;
        }
        break;

    case RESV_TOPO_RING:
        /* Simple cycle reservoir: unit weights, so |lambda| = 1 exactly. */
        for (uint32_t i = 0; i < N; i++) {
            r->row_ptr[i] = m->n;
            if (coo_push(m, (i + N - 1) % N, 1.0)) return RESV_ENOMEM;
        }
        break;

    case RESV_TOPO_SMALL_WORLD: {
        uint32_t k = (uint32_t)lround(density * N);
        if (k < 2) k = 2;
        if (k % 2) k++;
        if (k > N - 1) k = (N - 1) & ~1u;
        uint32_t *row = malloc((k ? k : 1) * sizeof *row);
        if (!row) return RESV_ENOMEM;
        for (uint32_t i = 0; i < N; i++) {
            r->row_ptr[i] = m->n;
            uint32_t n = 0;
            for (uint32_t d = 1; d <= k / 2; d++) {
                row[n++] = (i + d) % N;
                row[n++] = (i + N - d) % N;
            }
            for (uint32_t e = 0; e < n; e++) {
                if (rng_unit(rng) >= r->cfg.rewire_prob) continue;
                /* rewire to a random target that is not self and not already present */
                for (int tries = 0; tries < 32; tries++) {
                    uint32_t t = rng_below(rng, N);
                    int dup = (t == i);
                    for (uint32_t q = 0; q < n && !dup; q++) dup = (row[q] == t);
                    if (!dup) { row[e] = t; break; }
                }
            }
            for (uint32_t e = 0; e < n; e++)
                if (coo_push(m, row[e], rng_sym(rng))) { free(row); return RESV_ENOMEM; }
        }
        free(row);
        break;
    }
    }
    r->row_ptr[N] = m->n;
    r->nnz = m->n;
    return RESV_OK;
}

static void spmv(const resv *r, const resv_real *v, resv_real *out)
{
    for (uint32_t i = 0; i < r->N; i++) {
        resv_real s = 0;
        for (uint32_t p = r->row_ptr[i]; p < r->row_ptr[i + 1]; p++)
            s += r->val[p] * v[r->col_idx[p]];
        out[i] = s;
    }
}

/* Spectral radius by power iteration, taking the geometric mean growth rate so
 * that a complex-conjugate dominant pair (common for random W) still converges. */
static double estimate_spectral_radius(const resv *r, rng_t *rng, resv_real *v, resv_real *w)
{
    const int burn = 50, iters = 400;
    double norm = 0;
    for (uint32_t i = 0; i < r->N; i++) { v[i] = rng_sym(rng); norm += v[i] * v[i]; }
    norm = sqrt(norm);
    for (uint32_t i = 0; i < r->N; i++) v[i] /= norm;

    double logsum = 0;
    for (int k = 0; k < iters; k++) {
        spmv(r, v, w);
        double nn = 0;
        for (uint32_t i = 0; i < r->N; i++) nn += w[i] * w[i];
        nn = sqrt(nn);
        if (nn < 1e-300) return 0.0;   /* nilpotent (e.g. extremely sparse) */
        if (k >= burn) logsum += log(nn);
        for (uint32_t i = 0; i < r->N; i++) v[i] = w[i] / nn;
    }
    return exp(logsum / (iters - burn));
}

/* ------------------------------------------------------------ lifecycle -- */
resv_status resv_create(const resv_config *cfg, resv **out)
{
    if (!out) return RESV_EINVAL;
    *out = NULL;
    resv_status st = resv_config_validate(cfg);
    if (st) return st;

    resv *r = calloc(1, sizeof *r);
    if (!r) return RESV_ENOMEM;
    r->mem = sizeof *r;
    r->cfg = *cfg;
    r->N = cfg->size;
    r->nin = cfg->n_inputs;
    r->nout = cfg->n_outputs;
    r->F = 1 + r->nin + r->N;

    rng_t rng;
    rng_seed(&rng, cfg->seed);

    coo_t m = {0};
    st = build_topology(r, &rng, &m);
    if (st) { free(m.col); free(m.val); resv_destroy(r); return st; }
    /* shrink the build buffers into exact-size CSR arrays */
    r->col_idx = track_calloc(r, r->nnz, sizeof *r->col_idx);
    r->val = track_calloc(r, r->nnz, sizeof *r->val);
    if (!r->col_idx || !r->val) { free(m.col); free(m.val); resv_destroy(r); return RESV_ENOMEM; }
    if (r->nnz) {
        memcpy(r->col_idx, m.col, r->nnz * sizeof *r->col_idx);
        memcpy(r->val, m.val, r->nnz * sizeof *r->val);
    }
    free(m.col);
    free(m.val);

    r->w_in   = track_calloc(r, (size_t)r->N * r->nin, sizeof *r->w_in);
    r->bias   = track_calloc(r, r->N, sizeof *r->bias);
    r->x      = track_calloc(r, r->N, sizeof *r->x);
    r->pre    = track_calloc(r, r->N, sizeof *r->pre);
    r->u_last = track_calloc(r, r->nin, sizeof *r->u_last);
    r->z      = track_calloc(r, r->F, sizeof *r->z);
    r->w_out  = track_calloc(r, (size_t)r->nout * r->F, sizeof *r->w_out);
    if (!r->w_in || !r->bias || !r->x || !r->pre || !r->u_last || !r->z || !r->w_out) {
        resv_destroy(r);
        return RESV_ENOMEM;
    }

    /* scale W to the requested spectral radius (x and pre double as scratch) */
    if (cfg->topology == RESV_TOPO_RING) {
        r->rho_raw = 1.0;
    } else {
        r->rho_raw = estimate_spectral_radius(r, &rng, r->x, r->pre);
    }
    if (r->rho_raw > 0.0) {
        double s = cfg->spectral_radius / r->rho_raw;
        for (uint32_t p = 0; p < r->nnz; p++) r->val[p] *= s;
    }

    for (size_t i = 0; i < (size_t)r->N * r->nin; i++) r->w_in[i] = cfg->input_scaling * rng_sym(&rng);
    for (uint32_t i = 0; i < r->N; i++) r->bias[i] = cfg->bias_scaling * rng_sym(&rng);
    if (cfg->leak_min > 0 && cfg->leak_min < cfg->leak_rate) {
        r->leak = track_calloc(r, r->N, sizeof *r->leak);
        if (!r->leak) { resv_destroy(r); return RESV_ENOMEM; }
        double lo = log(cfg->leak_min), hi = log(cfg->leak_rate);
        for (uint32_t i = 0; i < r->N; i++) r->leak[i] = exp(lo + (hi - lo) * rng_unit(&rng));
    }

    resv_reset_state(r);
    *out = r;
    return RESV_OK;
}

void resv_destroy(resv *r)
{
    if (!r) return;
    free(r->row_ptr); free(r->col_idx); free(r->val);
    free(r->w_in); free(r->bias); free(r->x); free(r->pre); free(r->leak);
    free(r->u_last); free(r->z); free(r->w_out);
    free(r->A); free(r->B); free(r->pz);
    free(r);
}

void resv_reset_state(resv *r)
{
    memset(r->x, 0, r->N * sizeof *r->x);
    memset(r->u_last, 0, r->nin * sizeof *r->u_last);
}

/* ----------------------------------------------------------------- run --- */
static inline resv_real activate(resv_activation a, resv_real s)
{
    switch (a) {
    case RESV_ACT_TANH:    return tanh(s);
    case RESV_ACT_SIGMOID: return 1.0 / (1.0 + exp(-s));
    case RESV_ACT_LINEAR:  return s;
    }
    return s;
}

void resv_step(resv *r, const resv_real *u)
{
    const uint32_t N = r->N, nin = r->nin;
    const resv_real a = r->cfg.leak_rate;

    spmv(r, r->x, r->pre);
    for (uint32_t i = 0; i < N; i++) {
        resv_real s = r->pre[i] + r->bias[i];
        const resv_real *wi = r->w_in + (size_t)i * nin;
        for (uint32_t k = 0; k < nin; k++) s += wi[k] * u[k];
        r->pre[i] = activate(r->cfg.activation, s);
    }
    if (r->leak) {
        for (uint32_t i = 0; i < N; i++) r->x[i] += r->leak[i] * (r->pre[i] - r->x[i]);
    } else {
        for (uint32_t i = 0; i < N; i++) r->x[i] = (1 - a) * r->x[i] + a * r->pre[i];
    }

    memcpy(r->u_last, u, nin * sizeof *u);
    r->steps++;
}

static void build_z(resv *r)
{
    r->z[0] = 1.0;
    memcpy(r->z + 1, r->u_last, r->nin * sizeof *r->z);
    memcpy(r->z + 1 + r->nin, r->x, r->N * sizeof *r->z);
}

resv_status resv_predict(const resv *r, resv_real *y)
{
    if (!r->trained) return RESV_ESTATE;
    const uint32_t F = r->F, nin = r->nin;
    for (uint32_t o = 0; o < r->nout; o++) {
        const resv_real *w = r->w_out + (size_t)o * F;
        resv_real s = w[0];
        for (uint32_t k = 0; k < nin; k++) s += w[1 + k] * r->u_last[k];
        const resv_real *wx = w + 1 + nin;
        for (uint32_t i = 0; i < r->N; i++) s += wx[i] * r->x[i];
        y[o] = s;
    }
    return RESV_OK;
}

resv_status resv_run(resv *r, const resv_real *u, resv_real *y)
{
    resv_step(r, u);
    return resv_predict(r, y);
}

/* ------------------------------------------------------------ training --- */
resv_status resv_train_begin(resv *r)
{
    const size_t F = r->F;
    if (r->training) return RESV_ESTATE;

    if (r->cfg.readout == RESV_READOUT_RIDGE) {
        r->A = track_calloc(r, F * F, sizeof *r->A);
        r->B = track_calloc(r, F * r->nout, sizeof *r->B);
        if (!r->A || !r->B) {
            track_free(r, r->A, F * F * sizeof *r->A); r->A = NULL;
            track_free(r, r->B, F * r->nout * sizeof *r->B); r->B = NULL;
            return RESV_ENOMEM;
        }
    } else if (!r->A) {
        /* RLS: P persists across train_begin/finish so a model can keep learning */
        r->A = track_calloc(r, F * F, sizeof *r->A);
        r->pz = track_calloc(r, F, sizeof *r->pz);
        if (!r->A || !r->pz) {
            track_free(r, r->A, F * F * sizeof *r->A); r->A = NULL;
            track_free(r, r->pz, F * sizeof *r->pz); r->pz = NULL;
            return RESV_ENOMEM;
        }
        for (size_t i = 0; i < F; i++) r->A[i * F + i] = 1.0 / r->cfg.rls_delta;
        memset(r->w_out, 0, (size_t)r->nout * F * sizeof *r->w_out);
        r->trained = 1;   /* RLS yields a (poor) usable readout from the first sample */
    }
    r->training = 1;
    r->session_samples = 0;
    r->stride_count = 0;
    r->washout_left = r->cfg.washout;
    return RESV_OK;
}

static void ridge_accumulate(resv *r, const resv_real *target)
{
    const uint32_t F = r->F, nout = r->nout;
    const resv_real *z = r->z;
    for (uint32_t i = 0; i < F; i++) {
        resv_real zi = z[i];
        if (zi == 0) continue;
        resv_real *Ai = r->A + (size_t)i * F;
        for (uint32_t j = 0; j <= i; j++) Ai[j] += zi * z[j];
        for (uint32_t o = 0; o < nout; o++) r->B[(size_t)i * nout + o] += zi * target[o];
    }
}

static void rls_update(resv *r, const resv_real *target)
{
    const uint32_t F = r->F;
    const resv_real lam = r->cfg.rls_forget;
    resv_real *P = r->A, *pz = r->pz;
    const resv_real *z = r->z;

    resv_real denom = lam;
    for (uint32_t i = 0; i < F; i++) {
        const resv_real *Pi = P + (size_t)i * F;
        resv_real s = 0;
        for (uint32_t j = 0; j < F; j++) s += Pi[j] * z[j];
        pz[i] = s;
        denom += z[i] * s;
    }
    /* gain k = pz / denom; weights move along k by the a-priori error */
    for (uint32_t o = 0; o < r->nout; o++) {
        resv_real *w = r->w_out + (size_t)o * F;
        resv_real y = 0;
        for (uint32_t i = 0; i < F; i++) y += w[i] * z[i];
        resv_real e = (target[o] - y) / denom;
        for (uint32_t i = 0; i < F; i++) w[i] += e * pz[i];
    }
    /* P = (P - pz pz^T / denom) / lam  (P symmetric, so P z == (z^T P)^T) */
    const resv_real inv_d = 1.0 / denom, inv_l = 1.0 / lam;
    for (uint32_t i = 0; i < F; i++) {
        resv_real *Pi = P + (size_t)i * F;
        resv_real a = pz[i] * inv_d;
        for (uint32_t j = 0; j < F; j++) Pi[j] = (Pi[j] - a * pz[j]) * inv_l;
    }
}

resv_status resv_train_add(resv *r, const resv_real *u, const resv_real *target)
{
    if (!r->training) return RESV_ESTATE;
    resv_step(r, u);
    if (r->washout_left) { r->washout_left--; return RESV_OK; }
    if (r->cfg.train_stride > 1 && (r->stride_count++ % r->cfg.train_stride)) return RESV_OK;
    build_z(r);
    if (r->cfg.readout == RESV_READOUT_RIDGE) ridge_accumulate(r, target);
    else rls_update(r, target);
    r->train_samples++;
    r->session_samples++;
    return RESV_OK;
}

/* In-place Cholesky of the lower triangle of M (F x F); returns 0 on success. */
static int cholesky(resv_real *M, uint32_t F)
{
    for (uint32_t j = 0; j < F; j++) {
        resv_real *Mj = M + (size_t)j * F;
        resv_real s = Mj[j];
        for (uint32_t k = 0; k < j; k++) s -= Mj[k] * Mj[k];
        if (!(s > 0)) return -1;
        resv_real d = sqrt(s);
        Mj[j] = d;
        for (uint32_t i = j + 1; i < F; i++) {
            resv_real *Mi = M + (size_t)i * F;
            resv_real t = Mi[j];
            for (uint32_t k = 0; k < j; k++) t -= Mi[k] * Mj[k];
            Mi[j] = t / d;
        }
    }
    return 0;
}

resv_status resv_train_finish(resv *r)
{
    if (!r->training) return RESV_ESTATE;
    r->training = 0;
    if (r->cfg.readout == RESV_READOUT_RLS) return RESV_OK;

    const uint32_t F = r->F, nout = r->nout;
    const size_t abytes = (size_t)F * F * sizeof *r->A, bbytes = (size_t)F * nout * sizeof *r->B;
    resv_status st = RESV_OK;

    if (r->session_samples == 0) { st = RESV_ESTATE; goto out; }
    for (uint32_t i = 0; i < F; i++) r->A[(size_t)i * F + i] += r->cfg.ridge_lambda;
    if (cholesky(r->A, F)) { st = RESV_ENUMERIC; goto out; }

    /* solve L L^T w = b for each output column; z is scratch */
    for (uint32_t o = 0; o < nout; o++) {
        resv_real *v = r->z;
        for (uint32_t i = 0; i < F; i++) {          /* forward: L v = b */
            const resv_real *Li = r->A + (size_t)i * F;
            resv_real s = r->B[(size_t)i * nout + o];
            for (uint32_t k = 0; k < i; k++) s -= Li[k] * v[k];
            v[i] = s / Li[i];
        }
        resv_real *w = r->w_out + (size_t)o * F;
        for (uint32_t ii = F; ii-- > 0;) {          /* backward: L^T w = v */
            resv_real s = v[ii];
            for (uint32_t k = ii + 1; k < F; k++) s -= r->A[(size_t)k * F + ii] * w[k];
            w[ii] = s / r->A[(size_t)ii * F + ii];
        }
    }
    r->trained = 1;

out:
    track_free(r, r->A, abytes); r->A = NULL;
    track_free(r, r->B, bbytes); r->B = NULL;
    return st;
}

/* ------------------------------------------------------------ readout ---- */
size_t resv_readout_len(const resv *r) { return (size_t)r->nout * r->F; }

resv_status resv_get_readout(const resv *r, resv_real *w)
{
    if (!r->trained) return RESV_ESTATE;
    memcpy(w, r->w_out, resv_readout_len(r) * sizeof *w);
    return RESV_OK;
}

resv_status resv_set_readout(resv *r, const resv_real *w)
{
    if (r->training) return RESV_ESTATE;
    for (size_t i = 0; i < resv_readout_len(r); i++) if (!isfinite(w[i])) return RESV_EINVAL;
    memcpy(r->w_out, w, resv_readout_len(r) * sizeof *w);
    r->trained = 1;
    return RESV_OK;
}

/* ------------------------------------------------------------ queries ---- */
const resv_real *resv_state(const resv *r) { return r->x; }
const resv_config *resv_get_config(const resv *r) { return &r->cfg; }
int resv_is_trained(const resv *r) { return r->trained; }

void resv_get_info(const resv *r, resv_info *info)
{
    info->steps = r->steps;
    info->train_samples = r->train_samples;
    info->nnz = r->nnz;
    info->spectral_radius_raw = r->rho_raw;
    info->memory_bytes = r->mem;
}

double resv_rmse(const resv_real *pred, const resv_real *truth, size_t n, size_t stride)
{
    if (!n) return 0;
    double s = 0;
    for (size_t i = 0; i < n; i++) {
        double d = pred[i * stride] - truth[i * stride];
        s += d * d;
    }
    return sqrt(s / n);
}

double resv_nrmse(const resv_real *pred, const resv_real *truth, size_t n, size_t stride)
{
    if (!n) return 0;
    double mean = 0, var = 0;
    for (size_t i = 0; i < n; i++) mean += truth[i * stride];
    mean /= n;
    for (size_t i = 0; i < n; i++) { double d = truth[i * stride] - mean; var += d * d; }
    var /= n;
    return var > 0 ? resv_rmse(pred, truth, n, stride) / sqrt(var) : 0;
}
