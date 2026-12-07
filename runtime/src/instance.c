#include "instance.h"

#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define RESV_MAX_SIZE_HINT 512   /* stack feature buffer; larger reservoirs use the heap */

double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static double thread_cpu_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static void copy_str(char *dst, size_t cap, const char *src)
{
    size_t n = 0;
    if (src) for (; n + 1 < cap && src[n]; n++) dst[n] = src[n];
    dst[n] = 0;
}

/* -------------------------------------------------------------- registry -- */
static pthread_mutex_t reg_lock = PTHREAD_MUTEX_INITIALIZER;
static inst *slots[INST_MAX];
static int32_t next_id = 1;

static void inst_free(inst *i)
{
    free(i->base_w); free(i->pG); free(i->pg); free(i->bG); free(i->bg);
    resv_destroy(i->r);
    pthread_mutex_destroy(&i->eng);
    pthread_mutex_destroy(&i->st);
    free(i);
}

int reg_create(const resv_config *cfg, const char *name, int32_t pid, int32_t conn, inst **out)
{
    inst *i = calloc(1, sizeof *i);
    if (!i) return RESV_ENOMEM;
    int st = resv_create(cfg, &i->r);
    if (st) { free(i); return st; }
    pthread_mutex_init(&i->eng, NULL);
    pthread_mutex_init(&i->st, NULL);
    copy_str(i->name, sizeof i->name, name && *name ? name : "reservoir");
    copy_str(i->status, sizeof i->status, "created");
    i->owner_pid = pid;
    i->owner_conn = conn;
    i->attached = 1;
    i->lat_min_ns = INFINITY;
    i->refs = 1;   /* the registry's own reference */

    pthread_mutex_lock(&reg_lock);
    int slot = -1;
    for (int k = 0; k < INST_MAX && slot < 0; k++) if (!slots[k]) slot = k;
    if (slot < 0) {
        /* full: evict the oldest detached instance, if any */
        for (int k = 0; k < INST_MAX; k++)
            if (!slots[k]->attached && (slot < 0 || slots[k]->id < slots[slot]->id)) slot = k;
        if (slot >= 0) {
            inst *old = slots[slot];
            old->dead = 1;
            if (--old->refs == 0) inst_free(old);
        }
    }
    if (slot < 0) {
        pthread_mutex_unlock(&reg_lock);
        inst_free(i);
        return RESV_EFULL;
    }
    i->id = next_id++;
    slots[slot] = i;
    pthread_mutex_unlock(&reg_lock);
    if (out) *out = i;
    return RESV_OK;
}

inst *reg_get(int32_t id)
{
    inst *found = NULL;
    pthread_mutex_lock(&reg_lock);
    for (int k = 0; k < INST_MAX; k++)
        if (slots[k] && slots[k]->id == id) { found = slots[k]; found->refs++; break; }
    pthread_mutex_unlock(&reg_lock);
    return found;
}

void reg_put(inst *i)
{
    if (!i) return;
    pthread_mutex_lock(&reg_lock);
    int last = (--i->refs == 0);
    pthread_mutex_unlock(&reg_lock);
    if (last) inst_free(i);
}

int reg_remove(int32_t id)
{
    inst *victim = NULL;
    pthread_mutex_lock(&reg_lock);
    for (int k = 0; k < INST_MAX; k++)
        if (slots[k] && slots[k]->id == id) { victim = slots[k]; slots[k] = NULL; break; }
    int last = 0;
    if (victim) { victim->dead = 1; last = (--victim->refs == 0); }
    pthread_mutex_unlock(&reg_lock);
    if (last) inst_free(victim);
    return victim ? RESV_OK : RESV_ENOENT;
}

void reg_detach_conn(int32_t conn)
{
    pthread_mutex_lock(&reg_lock);
    for (int k = 0; k < INST_MAX; k++) {
        inst *i = slots[k];
        if (i && i->attached && i->owner_conn == conn) {
            i->attached = 0;
            pthread_mutex_lock(&i->st);
            copy_str(i->status, sizeof i->status, "detached");
            pthread_mutex_unlock(&i->st);
        }
    }
    pthread_mutex_unlock(&reg_lock);
}

size_t reg_list(int32_t *ids, size_t max)
{
    size_t n = 0;
    pthread_mutex_lock(&reg_lock);
    for (int k = 0; k < INST_MAX && n < max; k++) if (slots[k]) ids[n++] = slots[k]->id;
    pthread_mutex_unlock(&reg_lock);
    /* ascending ids, so views are stable */
    for (size_t a = 1; a < n; a++)
        for (size_t b = a; b > 0 && ids[b - 1] > ids[b]; b--) { int32_t t = ids[b]; ids[b] = ids[b - 1]; ids[b - 1] = t; }
    return n;
}

/* ------------------------------------------------------------ operations -- */
static void reset_stats_locked(inst *i)
{
    i->run_samples = 0;
    i->run_ns = 0;
    i->lat_calls = 0;
    i->lat_min_ns = INFINITY;
    i->lat_max_ns = 0;
    i->se_sum = i->t_sum = i->t_sq = 0;
    i->truth_n = 0;
}

/* ------------------------------------------------- personalization (eng held) */
static size_t feat_len(inst *i) { const resv_config *c = resv_get_config(i->r); return 1 + c->n_inputs + c->size; }

static void clear_accum(inst *i)
{
    size_t F = feat_len(i), nout = resv_get_config(i->r)->n_outputs;
    if (i->pG) memset(i->pG, 0, F * F * sizeof *i->pG);
    if (i->pg) memset(i->pg, 0, F * nout * sizeof *i->pg);
    i->pn = 0;
    i->pz2 = 0;
}

/* the trained readout becomes the baseline; samples gathered against an older baseline are dropped */
static int capture_baseline(inst *i)
{
    size_t len = resv_readout_len(i->r);
    if (!i->base_w && !(i->base_w = malloc(len * sizeof *i->base_w))) return RESV_ENOMEM;
    if (resv_get_readout(i->r, i->base_w)) return RESV_ESTATE;
    i->has_base = 1;
    i->personal = 0;
    i->p_rho = 0;
    i->pool_w = 0;
    clear_accum(i);
    return RESV_OK;
}

static void accumulate(inst *i, const double *u, const double *t)
{
    const resv_config *c = resv_get_config(i->r);
    const size_t nin = c->n_inputs, N = c->size, F = 1 + nin + N, nout = c->n_outputs;
    double z[1 + 64 + RESV_MAX_SIZE_HINT];
    double *zp = F <= sizeof z / sizeof *z ? z : malloc(F * sizeof *zp);
    if (!zp) return;
    zp[0] = 1;
    memcpy(zp + 1, u, nin * sizeof *zp);
    memcpy(zp + 1 + nin, resv_state(i->r), N * sizeof *zp);
    const double pw = i->p_wt > 0 ? i->p_wt : 1;
    double z2 = 0;
    for (size_t a = 0; a < F; a++) {
        double za = zp[a];
        z2 += za * za;
        if (za == 0) continue;
        double *Ga = i->pG + a * F, wa = pw * za;
        for (size_t b = 0; b <= a; b++) Ga[b] += wa * zp[b];
    }
    for (size_t o = 0; o < nout; o++) {
        const double *w = i->base_w + o * F;
        double yb = 0;
        for (size_t a = 0; a < F; a++) yb += w[a] * zp[a];
        double r = pw * (t[o] - yb);
        for (size_t a = 0; a < F; a++) i->pg[a * nout + o] += zp[a] * r;
    }
    i->pz2 += pw * z2;
    i->pn++;
    if (zp != z) free(zp);
}

/* z = [1, u, x] for the current engine state */
static double *make_z(inst *i, const double *u, double *buf, size_t cap)
{
    const resv_config *c = resv_get_config(i->r);
    const size_t nin = c->n_inputs, N = c->size, F = 1 + nin + N;
    double *zp = F <= cap ? buf : malloc(F * sizeof *zp);
    if (!zp) return NULL;
    zp[0] = 1;
    memcpy(zp + 1, u, nin * sizeof *zp);
    memcpy(zp + 1 + nin, resv_state(i->r), N * sizeof *zp);
    return zp;
}

static void accumulate_base(inst *i, const double *u, const double *t)
{
    const size_t F = feat_len(i), nout = resv_get_config(i->r)->n_outputs;
    double zb[1 + 64 + RESV_MAX_SIZE_HINT];
    double *z = make_z(i, u, zb, sizeof zb / sizeof *zb);
    if (!z) return;
    for (size_t a = 0; a < F; a++) {
        double za = z[a];
        if (za == 0) continue;
        double *Ga = i->bG + a * F;
        for (size_t b = 0; b <= a; b++) Ga[b] += za * z[b];
        for (size_t o = 0; o < nout; o++) i->bg[a * nout + o] += za * t[o];
    }
    i->bn++;
    if (z != zb) free(z);
}

/* solve (lower-triangular SPD M) W = B in place: M is overwritten by its Cholesky factor */
static int chol_solve(double *M, size_t F, const double *B, size_t nout, double *W)
{
    for (size_t j = 0; j < F; j++) {
        double *Mj = M + j * F, s = Mj[j];
        for (size_t k = 0; k < j; k++) s -= Mj[k] * Mj[k];
        if (!(s > 0)) return RESV_ENUMERIC;
        Mj[j] = sqrt(s);
        for (size_t r = j + 1; r < F; r++) {
            double *Mr = M + r * F, x = Mr[j];
            for (size_t k = 0; k < j; k++) x -= Mr[k] * Mj[k];
            Mr[j] = x / Mj[j];
        }
    }
    double *v = malloc(F * sizeof *v);
    if (!v) return RESV_ENOMEM;
    for (size_t o = 0; o < nout; o++) {
        for (size_t a = 0; a < F; a++) {
            double x = B[a * nout + o];
            for (size_t k = 0; k < a; k++) x -= M[a * F + k] * v[k];
            v[a] = x / M[a * F + a];
        }
        double *wo = W + o * F;
        for (size_t a = F; a-- > 0;) {
            double x = v[a];
            for (size_t k = a + 1; k < F; k++) x -= M[k * F + a] * wo[k];
            wo[a] = x / M[a * F + a];
        }
    }
    free(v);
    return RESV_OK;
}

/* pooled refit: (G_train + w G_cal + lam_rel tr(G_train)/F I) W = g_train + w g_cal.
 * The personal accumulator holds G_cal and sum z (t - z.w_base), so g_cal = pg + G_cal w_base. */
/* the pooled system without ridge: M (lower) = G_train + w G_cal, B = g_train + w g_cal */
static void pool_system(inst *i, double w, double *M, double *B)
{
    const size_t F = feat_len(i), nout = resv_get_config(i->r)->n_outputs;
    for (size_t a = 0; a < F; a++) {
        for (size_t b = 0; b <= a; b++) M[a * F + b] = i->bG[a * F + b] + (w > 0 ? w * i->pG[a * F + b] : 0);
        for (size_t o = 0; o < nout; o++) B[a * nout + o] = i->bg[a * nout + o];
    }
    if (w > 0) {
        for (size_t o = 0; o < nout; o++) {
            const double *wb = i->base_w + o * F;
            for (size_t a = 0; a < F; a++) {
                double s = i->pg[a * nout + o];
                for (size_t b = 0; b < F; b++) s += (b <= a ? i->pG[a * F + b] : i->pG[b * F + a]) * wb[b];
                B[a * nout + o] += w * s;
            }
        }
    }
}

static int pool_refit(inst *i, double w, double lam_rel, double *ms)
{
    const size_t F = feat_len(i), nout = resv_get_config(i->r)->n_outputs;
    if (!i->bG || !i->bn) return RESV_ESTATE;
    if (w > 0 && (!i->pG || !i->pn || !i->has_base)) return RESV_ESTATE;
    double t0 = now_ns();
    double *M = malloc(F * F * sizeof *M), *B = malloc(F * nout * sizeof *B), *W = malloc(F * nout * sizeof *W);
    int st = RESV_OK;
    if (!M || !B || !W) { st = RESV_ENOMEM; goto out; }
    double tr = 0;
    for (size_t a = 0; a < F; a++) tr += i->bG[a * F + a];
    double lam = lam_rel * tr / F;
    pool_system(i, w, M, B);
    for (size_t a = 0; a < F; a++) M[a * F + a] += lam;
    if (!(st = chol_solve(M, F, B, nout, W))) st = resv_set_readout(i->r, W);
    if (!st) { i->personal = w > 0; i->p_rho = w; i->pool_w = w; }
    i->refit_ms = (now_ns() - t0) / 1e6;
    if (ms) *ms = i->refit_ms;
out:
    free(M); free(B); free(W);
    return st;
}

static int refit(inst *i, double rho, double *ms)
{
    const size_t F = feat_len(i), nout = resv_get_config(i->r)->n_outputs;
    if (!i->has_base) return RESV_ESTATE;
    if (!i->pn || !(rho > 0)) return RESV_EINVAL;
    double t0 = now_ns();
    double lam = rho * i->pz2 / (double)i->pn;
    double *L = malloc(F * F * sizeof *L), *v = malloc(F * sizeof *v), *w = malloc(F * nout * sizeof *w);
    int st = RESV_OK;
    if (!L || !v || !w) { st = RESV_ENOMEM; goto out; }
    memcpy(L, i->pG, F * F * sizeof *L);
    for (size_t a = 0; a < F; a++) L[a * F + a] += lam;
    for (size_t j = 0; j < F && !st; j++) {                  /* Cholesky, lower triangle */
        double *Lj = L + j * F, s = Lj[j];
        for (size_t k = 0; k < j; k++) s -= Lj[k] * Lj[k];
        if (!(s > 0)) { st = RESV_ENUMERIC; break; }
        Lj[j] = sqrt(s);
        for (size_t r = j + 1; r < F; r++) {
            double *Lr = L + r * F, x = Lr[j];
            for (size_t k = 0; k < j; k++) x -= Lr[k] * Lj[k];
            Lr[j] = x / Lj[j];
        }
    }
    for (size_t o = 0; o < nout && !st; o++) {               /* w = w_base + (G + lam I)^-1 g */
        for (size_t a = 0; a < F; a++) {
            double x = i->pg[a * nout + o];
            for (size_t k = 0; k < a; k++) x -= L[a * F + k] * v[k];
            v[a] = x / L[a * F + a];
        }
        double *wo = w + o * F;
        for (size_t a = F; a-- > 0;) {
            double x = v[a];
            for (size_t k = a + 1; k < F; k++) x -= L[k * F + a] * wo[k];
            wo[a] = x / L[a * F + a];
        }
        for (size_t a = 0; a < F; a++) wo[a] += i->base_w[o * F + a];
    }
    if (!st) st = resv_set_readout(i->r, w);
    if (!st) { i->personal = 1; i->p_rho = rho; }
    i->refit_ms = (now_ns() - t0) / 1e6;
    if (ms) *ms = i->refit_ms;
out:
    free(L); free(v); free(w);
    return st;
}

int inst_outstats(inst *i, double *n, double *mu, double *S)
{
    pthread_mutex_lock(&i->eng);
    const size_t F = feat_len(i), nout = resv_get_config(i->r)->n_outputs;
    const double w = i->pool_w;
    int st = RESV_OK;
    double *M = NULL, *B = NULL, *W = NULL, *GW = NULL;
    if (!i->bG || !i->bn || (w > 0 && (!i->pG || !i->has_base))) { st = RESV_ESTATE; goto out; }
    M = malloc(F * F * sizeof *M); B = malloc(F * nout * sizeof *B);
    W = malloc(F * nout * sizeof *W); GW = calloc(F * nout, sizeof *GW);
    if (!M || !B || !W || !GW) { st = RESV_ENOMEM; goto out; }
    if ((st = resv_get_readout(i->r, W))) goto out;
    pool_system(i, w, M, B);
    /* GW = M_sym W^T (F x nout) */
    for (size_t a = 0; a < F; a++)
        for (size_t b = 0; b <= a; b++) {
            double m = M[a * F + b];
            if (m == 0) continue;
            for (size_t o = 0; o < nout; o++) {
                GW[a * nout + o] += m * W[o * F + b];
                if (b != a) GW[b * nout + o] += m * W[o * F + a];
            }
        }
    /* targets are one-hot and z[0] = 1, so B[0][c] is the class weight and B[:, c] the class feature sum */
    double tot = 0;
    for (size_t c = 0; c < nout; c++) {
        n[c] = B[c];
        tot += n[c] > 0 ? n[c] : 0;
        for (size_t o = 0; o < nout; o++) {
            double s = 0;
            for (size_t a = 0; a < F; a++) s += B[a * nout + c] * W[o * F + a];
            mu[c * nout + o] = n[c] > 1e-12 ? s / n[c] : 0;
        }
    }
    for (size_t o = 0; o < nout; o++)
        for (size_t p = 0; p < nout; p++) {
            double s = 0;
            for (size_t a = 0; a < F; a++) s += W[o * F + a] * GW[a * nout + p];
            for (size_t c = 0; c < nout; c++) if (n[c] > 1e-12) s -= n[c] * mu[c * nout + o] * mu[c * nout + p];
            S[o * nout + p] = tot > 0 ? s / tot : 0;
        }
out:
    pthread_mutex_unlock(&i->eng);
    free(M); free(B); free(W); free(GW);
    return st;
}

int inst_personal(inst *i, uint32_t op, double value, double value2, double *out)
{
    const char *status = NULL;
    char buf[RESV_TEXT_LEN];
    int st = RESV_OK;
    pthread_mutex_lock(&i->eng);
    const size_t F = feat_len(i), nout = resv_get_config(i->r)->n_outputs;
    if (out) *out = 0;
    switch (op) {
    case RESV_PERS_LEARN_ON:
        if (!i->has_base) { st = RESV_ESTATE; break; }
        if (!i->pG) {
            i->pG = calloc(F * F, sizeof *i->pG);
            i->pg = calloc(F * nout, sizeof *i->pg);
            if (!i->pG || !i->pg) { free(i->pG); free(i->pg); i->pG = i->pg = NULL; st = RESV_ENOMEM; break; }
        }
        i->learning = 1;
        i->p_wt = value > 0 ? value : 1;
        status = "learning on";
        break;
    case RESV_PERS_LEARN_OFF:
        i->learning = 0;
        status = "learning off";
        break;
    case RESV_PERS_REFIT:
        st = refit(i, value > 0 ? value : 10, out);
        if (!st) { snprintf(buf, sizeof buf, "personal readout (%llu samples, rho %g)", (unsigned long long)i->pn, i->p_rho); status = buf; }
        break;
    case RESV_PERS_REVERT:
        if (!i->has_base) { st = RESV_ESTATE; break; }
        st = resv_set_readout(i->r, i->base_w);
        if (!st) { i->personal = 0; i->p_rho = 0; i->pool_w = 0; status = "baseline readout"; }
        break;
    case RESV_PERS_BASELINE:
        st = capture_baseline(i);
        if (!st) status = "baseline saved";
        break;
    case RESV_PERS_CLEAR:
        clear_accum(i);
        status = "samples cleared";
        break;
    case RESV_PERS_KEEP_BASE:
        if (!i->bG) {
            i->bG = calloc(F * F, sizeof *i->bG);
            i->bg = calloc(F * nout, sizeof *i->bg);
            if (!i->bG || !i->bg) { free(i->bG); free(i->bg); i->bG = i->bg = NULL; st = RESV_ENOMEM; break; }
        } else {
            memset(i->bG, 0, F * F * sizeof *i->bG);
            memset(i->bg, 0, F * nout * sizeof *i->bg);
        }
        i->bn = 0;
        i->keep_base = 1;
        status = "keeping training statistics";
        break;
    case RESV_PERS_POOL:
        st = pool_refit(i, value, value2, out);
        if (!st) { snprintf(buf, sizeof buf, value > 0 ? "pooled recalibration (%llu samples)" : "readout from training statistics", (unsigned long long)i->pn); status = buf; }
        break;
    default:
        st = RESV_EINVAL;
    }
    pthread_mutex_unlock(&i->eng);
    if (status) inst_set_status(i, status);
    return st;
}

/* ------------------------------------------------------------ model store -- */
const char *inst_store_dir = "/data/var/resv";

static int store_path(const char *name, char *path, size_t cap)
{
    size_t n = strlen(name);
    if (!n || n >= RESV_NAME_LEN) return RESV_EINVAL;
    for (size_t k = 0; k < n; k++) {
        char ch = name[k];
        if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '-')) return RESV_EINVAL;
    }
    snprintf(path, cap, "%s/%s.model", inst_store_dir, name);
    return RESV_OK;
}

typedef struct {
    char magic[8];
    uint32_t n_inputs, n_outputs, size, topology, activation, has_base, keep_base, pad;
    uint64_t seed, F, bn;
    double spectral_radius, sparsity, leak_rate, leak_min, input_scaling, bias_scaling;
} model_hdr;

static void fill_hdr(inst *i, model_hdr *h)
{
    const resv_config *c = resv_get_config(i->r);
    memset(h, 0, sizeof *h);
    memcpy(h->magic, "RESVMDL1", 8);
    h->n_inputs = c->n_inputs; h->n_outputs = c->n_outputs; h->size = c->size; h->topology = c->topology; h->activation = c->activation;
    h->seed = c->seed; h->F = feat_len(i);
    h->spectral_radius = c->spectral_radius; h->sparsity = c->sparsity; h->leak_rate = c->leak_rate; h->leak_min = c->leak_min;
    h->input_scaling = c->input_scaling; h->bias_scaling = c->bias_scaling;
}

int inst_save(inst *i, const char *name)
{
    char path[512], tmp[520];
    int st = store_path(name, path, sizeof path);
    if (st) return st;
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    pthread_mutex_lock(&i->eng);
    const size_t F = feat_len(i), nout = resv_get_config(i->r)->n_outputs, len = resv_readout_len(i->r);
    model_hdr h;
    fill_hdr(i, &h);
    h.has_base = i->has_base; h.keep_base = i->bG != NULL; h.bn = i->bn;
    double *w = malloc(len * sizeof *w);
    FILE *f = w ? fopen(tmp, "wb") : NULL;
    if (!w || !f || resv_get_readout(i->r, w)) st = w && !f ? RESV_EINVAL : RESV_ESTATE;
    else {
        int ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(w, sizeof *w, len, f) == len;
        if (ok && h.has_base) ok = fwrite(i->base_w, sizeof *i->base_w, len, f) == len;
        if (ok && h.keep_base) ok = fwrite(i->bG, sizeof *i->bG, F * F, f) == F * F && fwrite(i->bg, sizeof *i->bg, F * nout, f) == F * nout;
        st = ok ? RESV_OK : RESV_EINVAL;
    }
    if (f) { if (fclose(f)) st = RESV_EINVAL; if (!st) st = rename(tmp, path) ? RESV_EINVAL : RESV_OK; else remove(tmp); }
    free(w);
    pthread_mutex_unlock(&i->eng);
    return st;
}

int inst_load(inst *i, const char *name)
{
    char path[512];
    int st = store_path(name, path, sizeof path);
    if (st) return st;
    FILE *f = fopen(path, "rb");
    if (!f) return RESV_ENOENT;
    pthread_mutex_lock(&i->eng);
    const size_t F = feat_len(i), nout = resv_get_config(i->r)->n_outputs, len = resv_readout_len(i->r);
    model_hdr h, want;
    fill_hdr(i, &want);
    double *w = NULL, *bw = NULL, *G = NULL, *g = NULL;
    if (fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, want.magic, 8) || h.n_inputs != want.n_inputs || h.n_outputs != want.n_outputs ||
        h.size != want.size || h.topology != want.topology || h.activation != want.activation || h.seed != want.seed || h.F != F ||
        h.spectral_radius != want.spectral_radius || h.sparsity != want.sparsity || h.leak_rate != want.leak_rate ||
        h.leak_min != want.leak_min || h.input_scaling != want.input_scaling || h.bias_scaling != want.bias_scaling) {
        st = RESV_EINVAL;                                /* a model for another configuration */
        goto out;
    }
    w = malloc(len * sizeof *w);
    if (h.has_base) bw = malloc(len * sizeof *bw);
    if (h.keep_base) { G = malloc(F * F * sizeof *G); g = malloc(F * nout * sizeof *g); }
    if (!w || (h.has_base && !bw) || (h.keep_base && (!G || !g))) { st = RESV_ENOMEM; goto out; }
    if (fread(w, sizeof *w, len, f) != len || (bw && fread(bw, sizeof *bw, len, f) != len) ||
        (G && (fread(G, sizeof *G, F * F, f) != F * F || fread(g, sizeof *g, F * nout, f) != F * nout))) { st = RESV_EINVAL; goto out; }
    if ((st = resv_set_readout(i->r, w))) goto out;
    if (bw) { free(i->base_w); i->base_w = bw; bw = NULL; i->has_base = 1; }
    if (G) { free(i->bG); free(i->bg); i->bG = G; i->bg = g; G = g = NULL; i->bn = h.bn; i->keep_base = 1; }
    i->personal = 0; i->p_rho = 0; i->pool_w = 0;
    clear_accum(i);
out:
    pthread_mutex_unlock(&i->eng);
    fclose(f);
    free(w); free(bw); free(G); free(g);
    return st;
}

int inst_inbox_post(inst *i, const char *text)
{
    pthread_mutex_lock(&i->st);
    int st = RESV_OK;
    if (i->inbox_n == RESV_INBOX_SLOTS) st = RESV_EFULL;
    else {
        copy_str(i->inbox[(i->inbox_head + i->inbox_n) % RESV_INBOX_SLOTS], RESV_INBOX_LEN, text);
        i->inbox_n++;
    }
    pthread_mutex_unlock(&i->st);
    return st;
}

int inst_inbox_take(inst *i, char *out)
{
    pthread_mutex_lock(&i->st);
    int got = 0;
    if (i->inbox_n) {
        memcpy(out, i->inbox[i->inbox_head], RESV_INBOX_LEN);
        i->inbox_head = (i->inbox_head + 1) % RESV_INBOX_SLOTS;
        i->inbox_n--;
        got = 1;
    }
    pthread_mutex_unlock(&i->st);
    return got;
}

int inst_reset(inst *i)
{
    pthread_mutex_lock(&i->eng);
    resv_reset_state(i->r);
    pthread_mutex_unlock(&i->eng);
    pthread_mutex_lock(&i->st);
    reset_stats_locked(i);
    pthread_mutex_unlock(&i->st);
    return RESV_OK;
}

int inst_train_begin(inst *i)
{
    pthread_mutex_lock(&i->eng);
    int st = resv_train_begin(i->r);
    pthread_mutex_unlock(&i->eng);
    if (!st) inst_set_status(i, "training");
    return st;
}

int inst_train(inst *i, size_t n, const double *u, const double *y)
{
    const resv_config *c = resv_get_config(i->r);
    int st = RESV_OK;
    double c0 = thread_cpu_ns();
    pthread_mutex_lock(&i->eng);
    for (size_t k = 0; k < n && !st; k++) {
        st = resv_train_add(i->r, u + k * c->n_inputs, y + k * c->n_outputs);
        if (!st && i->keep_base && i->bG) accumulate_base(i, u + k * c->n_inputs, y + k * c->n_outputs);
    }
    pthread_mutex_unlock(&i->eng);
    double dc = thread_cpu_ns() - c0;
    pthread_mutex_lock(&i->st);
    i->cpu_ns += dc;
    pthread_mutex_unlock(&i->st);
    return st;
}

/* sequence-to-one: drive the reservoir through rows 0..n-2, learn the target at row n-1 */
int inst_train_last(inst *i, size_t n, const double *u, const double *y)
{
    const resv_config *c = resv_get_config(i->r);
    if (!n) return RESV_EINVAL;
    double c0 = thread_cpu_ns();
    pthread_mutex_lock(&i->eng);
    for (size_t k = 0; k + 1 < n; k++) resv_step(i->r, u + k * c->n_inputs);
    int st = resv_train_add(i->r, u + (n - 1) * c->n_inputs, y);
    if (!st && i->keep_base && i->bG) accumulate_base(i, u + (n - 1) * c->n_inputs, y);
    pthread_mutex_unlock(&i->eng);
    double dc = thread_cpu_ns() - c0;
    pthread_mutex_lock(&i->st);
    i->cpu_ns += dc;
    pthread_mutex_unlock(&i->st);
    return st;
}

int inst_train_finish(inst *i, double *ms)
{
    double t0 = now_ns(), c0 = thread_cpu_ns();
    pthread_mutex_lock(&i->eng);
    int st = resv_train_finish(i->r);
    if (!st) capture_baseline(i);
    pthread_mutex_unlock(&i->eng);
    double dt = (now_ns() - t0) / 1e6, dc = thread_cpu_ns() - c0;
    pthread_mutex_lock(&i->st);
    i->cpu_ns += dc;
    i->train_ms = dt;
    reset_stats_locked(i);
    copy_str(i->status, sizeof i->status, st ? "training failed" : "trained");
    pthread_mutex_unlock(&i->st);
    if (ms) *ms = dt;
    return st;
}

int inst_run(inst *i, size_t n, const double *u, const double *truth, double *y, uint32_t flags)
{
    const resv_config *c = resv_get_config(i->r);
    const uint32_t nin = c->n_inputs, nout = c->n_outputs;
    int st = RESV_OK;

    double c0 = thread_cpu_ns();
    pthread_mutex_lock(&i->eng);
    double t0 = now_ns();
    const int learn = truth && i->learning && i->has_base && i->pG;
    for (size_t k = 0; k < n && !st; k++) {
        st = resv_run(i->r, u + k * nin, y + k * nout);
        if (learn && !st) accumulate(i, u + k * nin, truth + k * nout);
    }
    double dt = now_ns() - t0;
    uint32_t sn = c->size < STATE_SNAP ? c->size : STATE_SNAP;
    float snap[STATE_SNAP];
    const resv_real *x = resv_state(i->r);
    for (uint32_t k = 0; k < sn; k++) snap[k] = (float)x[k];
    pthread_mutex_unlock(&i->eng);
    double dc = thread_cpu_ns() - c0;
    if (st) return st;

    pthread_mutex_lock(&i->st);
    i->cpu_ns += dc;
    i->run_ns += dt;
    i->run_samples += n;
    if (n) {
        double per = dt / n;
        i->lat_win[i->lat_calls++ % RESV_LAT_WINDOW] = (float)per;
        if (per < i->lat_min_ns) i->lat_min_ns = per;
        if (per > i->lat_max_ns) i->lat_max_ns = per;
    }
    for (size_t k = 0; k < n; k++) {
        viz_sample *v = &i->ring[i->seq % VIZ_RING];
        memset(v, 0, sizeof *v);
        for (uint32_t d = 0; d < nin && d < VIZ_DIMS; d++) v->u[d] = (float)u[k * nin + d];
        v->mark = (uint8_t)((flags >> 1) & 7);
        for (uint32_t d = 0; d < nout && d < VIZ_DIMS; d++) v->y[d] = (float)y[k * nout + d];
        if (truth) {
            v->has_truth = 1;
            for (uint32_t d = 0; d < nout; d++) {
                double t = truth[k * nout + d], e = y[k * nout + d] - t;
                if (d < VIZ_DIMS) v->t[d] = (float)t;
                i->se_sum += e * e;
                i->t_sum += t;
                i->t_sq += t * t;
                i->truth_n++;
            }
        }
        i->seq++;
    }
    memcpy(i->state, snap, sn * sizeof *snap);
    i->state_n = sn;
    pthread_mutex_unlock(&i->st);
    return RESV_OK;
}

int inst_report(inst *i, const char *key, double value)
{
    if (!key || !*key) return RESV_EINVAL;
    pthread_mutex_lock(&i->st);
    uint32_t k = 0;
    while (k < i->n_metrics && strncmp(i->metrics[k].key, key, RESV_KEY_LEN)) k++;
    int st = RESV_OK;
    if (k == i->n_metrics) {
        if (k == RESV_MAX_METRICS) st = RESV_EFULL;
        else { copy_str(i->metrics[k].key, RESV_KEY_LEN, key); i->n_metrics++; }
    }
    if (!st) i->metrics[k].value = value;
    pthread_mutex_unlock(&i->st);
    return st;
}

int inst_set_status(inst *i, const char *text)
{
    pthread_mutex_lock(&i->st);
    copy_str(i->status, sizeof i->status, text);
    pthread_mutex_unlock(&i->st);
    return RESV_OK;
}

static int cmp_float(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* Exact percentiles over the recent latency window (nearest-rank). */
static void lat_percentiles(const inst *i, double *p50, double *p99)
{
    size_t n = i->lat_calls < RESV_LAT_WINDOW ? (size_t)i->lat_calls : RESV_LAT_WINDOW;
    *p50 = *p99 = 0;
    if (!n) return;
    float w[RESV_LAT_WINDOW];
    memcpy(w, i->lat_win, n * sizeof *w);
    qsort(w, n, sizeof *w, cmp_float);
    *p50 = w[(size_t)ceil(0.50 * n) - 1];
    *p99 = w[(size_t)ceil(0.99 * n) - 1];
}

void inst_stats(inst *i, resv_stats *s)
{
    memset(s, 0, sizeof *s);
    resv_info info;
    pthread_mutex_lock(&i->eng);
    resv_get_info(i->r, &info);
    s->config = *resv_get_config(i->r);
    s->trained = resv_is_trained(i->r);
    pthread_mutex_unlock(&i->eng);

    s->id = i->id;
    s->attached = i->attached;
    s->owner_pid = i->owner_pid;
    memcpy(s->name, i->name, sizeof s->name);
    s->nnz = info.nnz;
    s->memory_bytes = info.memory_bytes;
    s->steps = info.steps;
    s->train_samples = info.train_samples;

    pthread_mutex_lock(&i->st);
    memcpy(s->status, i->status, sizeof s->status);
    s->run_samples = i->run_samples;
    s->train_ms = i->train_ms;
    s->cpu_ms = i->cpu_ns / 1e6;
    if (i->run_samples) {
        s->lat_min_us = i->lat_min_ns / 1e3;
        s->lat_max_us = i->lat_max_ns / 1e3;
        s->lat_mean_us = i->run_ns / i->run_samples / 1e3;
        double p50, p99;
        lat_percentiles(i, &p50, &p99);
        s->lat_p50_us = p50 / 1e3;
        s->lat_p99_us = p99 / 1e3;
        s->throughput_sps = i->run_ns > 0 ? i->run_samples / (i->run_ns / 1e9) : 0;
    }
    if (i->truth_n) {
        double n = (double)i->truth_n, mean = i->t_sum / n;
        double var = i->t_sq / n - mean * mean;
        s->rmse = sqrt(i->se_sum / n);
        s->nrmse = var > 0 ? s->rmse / sqrt(var) : 0;
    }
    s->n_metrics = i->n_metrics;
    pthread_mutex_unlock(&i->st);
    pthread_mutex_lock(&i->eng);
    s->learning = i->learning;
    s->readout_mode = !s->trained ? -1 : i->personal;
    s->personal_n = i->pn;
    s->personal_rho = i->p_rho;
    s->refit_ms = i->refit_ms;
    s->personal_bytes = i->pG ? (uint64_t)(feat_len(i) * (feat_len(i) + resv_get_config(i->r)->n_outputs)) * sizeof(double) : 0;
    pthread_mutex_unlock(&i->eng);
    pthread_mutex_lock(&i->st);
    memcpy(s->metrics, i->metrics, sizeof s->metrics);
    pthread_mutex_unlock(&i->st);
}
