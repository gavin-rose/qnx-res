/*
 * resv-grip: prosthetic grip decoding demo (GRABMyo participant pack, see scripts/make_emg_pack.py).
 *
 * Two decoders run on the same recorded forearm EMG:
 *   - LDA on Hudgins time-domain features (MAV, WL, ZC, SSC over 195 ms), the clinical standard
 *   - an echo state network hosted in resvd (log MAV + log WL per 9.8 ms frame, 1000 units)
 * Day 1 trains both. On a new day, one repetition of every grip recalibrates both (pooled refit).
 * Settings are the locked GRABMyo stream-mode choices (build/emg/stream-choice.json).
 *
 *   resv-grip --bench [--pack=datasets/emg-grip-p14.bin]     accuracy and timings, days 2 and 3
 *            [--trials=file.csv]                              also write per-repetition hits (scripts/grips_needed.py)
 *   resv-grip --demo  [--pack=...] [--speed=1] [--prio=30]     driven from the dashboard (inbox commands);
 *                                                              decodes at SCHED_FIFO priority --prio (0: leave as is)
 */
#define _POSIX_C_SOURCE 200809L
#include "resv_client.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NCH 16
#define NG 17
#define NT 7
#define NS 10240
#define FRAME 20
#define NFR (NS / FRAME)            /* 512 frames per trial */
#define WIN 400
#define STEP 100
#define NDEC 98                     /* decisions at samples 500, 600, ..., 10200 */
#define NIN (2 * NCH)               /* reservoir inputs */
#define NTD (4 * NCH)               /* LDA features */
#define K_LDA 5                     /* locked majority-vote length (decisions) */

/* locked settings */
static const double LDA_C = 0.5, LDA_GAMMA = 0.001, POOL_ALPHA_LDA = 3, POOL_ALPHA_ESN = 3, ESN_RIDGE = 0.01;

typedef struct {
    int32_t fs, nch, ndays, ngest, ntrials, nsamp, participant;
    float uv;
    double sos[4][6], nb[3], na[3];
    char names[NG][32];
    int16_t *raw;
} pack_t;

static pack_t P;
static int retrain;                 /* --retrain: ignore a saved model */
static int32_t progress_id;
static const char *script;          /* --script=cmd;cmd;...: commands queued at start (testing without the page); "quit" exits */         /* also report training progress here (the page's instance), if set */
/* per day/gesture/trial: frames (NFR x NIN, log features) and TD features (NDEC x NTD) */
static float *FR, *TD;
static double rest_rms[NCH];

#define TIDX(d, g, t) ((((size_t)(d) * NG) + (g)) * NT + (t))

static int prio = 30, prio_got;   /* requested and actual decoding priority (--prio) */
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec / 1e9; }
static void die(const char *m) { fprintf(stderr, "resv-grip: %s\n", m); exit(1); }
static void check(int st, const char *what) { if (st) { fprintf(stderr, "resv-grip: %s: %s\n", what, resvc_strerror(st)); exit(1); } }

static void load_pack(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    char magic[8];
    if (fread(magic, 8, 1, f) != 1 || memcmp(magic, "EMGPACK1", 8)) die("not an EMG pack");
    int32_t h[7];
    if (fread(h, sizeof h, 1, f) != 1 || fread(&P.uv, 4, 1, f) != 1) die("short header");
    P.fs = h[0]; P.nch = h[1]; P.ndays = h[2]; P.ngest = h[3]; P.ntrials = h[4]; P.nsamp = h[5]; P.participant = h[6];
    if (P.nch != NCH || P.ngest != NG || P.ntrials != NT || P.nsamp != NS) die("unexpected pack shape");
    if (fread(P.sos, sizeof P.sos, 1, f) != 1 || fread(P.nb, sizeof P.nb, 1, f) != 1 || fread(P.na, sizeof P.na, 1, f) != 1) die("short filter");
    if (fread(P.names, sizeof P.names, 1, f) != 1) die("short names");
    size_t n = (size_t)P.ndays * NG * NT * NS * NCH;
    P.raw = malloc(n * sizeof *P.raw);
    if (!P.raw || fread(P.raw, sizeof *P.raw, n, f) != n) die("short data");
    fclose(f);
}

/* causal filtering of one trial: 4 band-pass biquads then the notch (transposed direct form II, zero state) */
static void filter_trial(const int16_t *in, double *out)
{
    const double scale = P.uv / 1000.0;   /* to mV */
    for (int c = 0; c < NCH; c++) {
        double z[5][2] = {{0}};
        for (int s = 0; s < NS; s++) {
            double x = in[(size_t)s * NCH + c] * scale;
            for (int k = 0; k < 4; k++) {
                const double *q = P.sos[k];          /* b0 b1 b2 a0 a1 a2 (a0 = 1) */
                double y = q[0] * x + z[k][0];
                z[k][0] = q[1] * x - q[4] * y + z[k][1];
                z[k][1] = q[2] * x - q[5] * y;
                x = y;
            }
            double y = (P.nb[0] * x + z[4][0]) / P.na[0];
            z[4][0] = (P.nb[1] * x - P.na[1] * y + z[4][1]) / P.na[0];
            z[4][1] = (P.nb[2] * x - P.na[2] * y) / P.na[0];
            out[(size_t)s * NCH + c] = y;
        }
    }
}

/* frames and TD features for every trial (TD thresholds need the day-1 rest RMS first) */
static void features(void)
{
    size_t ntr = (size_t)P.ndays * NG * NT;
    FR = malloc(ntr * NFR * NIN * sizeof *FR);
    TD = malloc(ntr * NDEC * NTD * sizeof *TD);
    double *x = malloc((size_t)NS * NCH * sizeof *x);
    double *cum = malloc((size_t)(NS + 1) * sizeof *cum);
    if (!FR || !TD || !x || !cum) die("out of memory");
    /* rest RMS over day-1 rest trials */
    double ss[NCH] = {0};
    for (int t = 0; t < NT; t++) {
        filter_trial(P.raw + TIDX(0, NG - 1, t) * NS * NCH, x);
        for (int s = 0; s < NS; s++) for (int c = 0; c < NCH; c++) ss[c] += x[(size_t)s * NCH + c] * x[(size_t)s * NCH + c];
    }
    for (int c = 0; c < NCH; c++) rest_rms[c] = sqrt(ss[c] / (NT * (double)NS));
    for (int d = 0; d < P.ndays; d++)
        for (int g = 0; g < NG; g++)
            for (int t = 0; t < NT; t++) {
                size_t ti = TIDX(d, g, t);
                filter_trial(P.raw + ti * NS * NCH, x);
                float *fr = FR + ti * NFR * NIN, *td = TD + ti * NDEC * NTD;
                for (int c = 0; c < NCH; c++) {
                    /* frames: log mean |x|, log sum |dx| (dx[0] = 0) */
                    for (int f = 0; f < NFR; f++) {
                        double a = 0, w = 0;
                        for (int s = f * FRAME; s < (f + 1) * FRAME; s++) {
                            double v = x[(size_t)s * NCH + c];
                            a += fabs(v);
                            if (s) w += fabs(v - x[(size_t)(s - 1) * NCH + c]);
                        }
                        fr[f * NIN + c] = (float)log(a / FRAME + 1e-4);
                        fr[f * NIN + NCH + c] = (float)log(w + 1e-4);
                    }
                    /* TD: per-sample indicators, window sums over [t-WIN, t) */
                    double thr = LDA_C * rest_rms[c];
                    for (int kind = 0; kind < 4; kind++) {
                        cum[0] = 0;
                        for (int s = 0; s < NS; s++) {
                            double v = x[(size_t)s * NCH + c], ind = 0;
                            if (kind == 0) ind = fabs(v);
                            else if (kind == 1) ind = s ? fabs(v - x[(size_t)(s - 1) * NCH + c]) : 0;
                            else if (kind == 2) {
                                if (s + 1 < NS) { double n = x[(size_t)(s + 1) * NCH + c]; ind = (v * n < 0 && fabs(v - n) >= thr) ? 1 : 0; }
                            } else if (s >= 1 && s + 1 < NS) {
                                double p = x[(size_t)(s - 1) * NCH + c], n = x[(size_t)(s + 1) * NCH + c];
                                ind = ((v - p) * (v - n) >= thr * thr) ? 1 : 0;
                            }
                            cum[s + 1] = cum[s] + ind;
                        }
                        for (int k = 0; k < NDEC; k++) {
                            int te = 500 + k * STEP;
                            double v = cum[te] - cum[te - WIN];
                            td[k * NTD + kind * NCH + c] = (float)(kind == 0 ? v / WIN : v);
                        }
                    }
                }
            }
    free(x); free(cum);
}

/* ---------------------------------------------------------------- streams */
typedef struct { int g, t; } trial_t;

static uint64_t rng_s;
static uint64_t rng_next(void) { rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27; return rng_s * 2685821657736338717ULL; }

/* trials of (gestures x trial range) in a fixed shuffled order */
static int make_stream(trial_t *out, int t0, int t1, uint64_t seed)
{
    int n = 0;
    for (int g = 0; g < NG; g++) for (int t = t0; t < t1; t++) out[n++] = (trial_t){g, t};
    rng_s = seed * 0x9E3779B97F4A7C15ULL + 1;
    for (int i = n - 1; i > 0; i--) { int j = (int)(rng_next() % (uint64_t)(i + 1)); trial_t tmp = out[i]; out[i] = out[j]; out[j] = tmp; }
    return n;
}

/* ---------------------------------------------------------------- LDA */
typedef struct { double W[NG][NTD], b[NG], mu[NG][NTD], Lc[NTD * NTD]; } lda_t;   /* Lc: Cholesky factor of the shrunk covariance */

static void lda_stats(const double *X, const int *y, const double *w, size_t n, double mu[NG][NTD], double *S)
{
    double sw[NG] = {0}, tw = 0;
    memset(mu, 0, sizeof(double) * NG * NTD);
    for (size_t i = 0; i < n; i++) { sw[y[i]] += w[i]; for (int f = 0; f < NTD; f++) mu[y[i]][f] += w[i] * X[i * NTD + f]; }
    for (int c = 0; c < NG; c++) for (int f = 0; f < NTD; f++) mu[c][f] /= sw[c] > 0 ? sw[c] : 1;
    memset(S, 0, sizeof(double) * NTD * NTD);
    for (size_t i = 0; i < n; i++) {
        double r[NTD];
        for (int f = 0; f < NTD; f++) r[f] = X[i * NTD + f] - mu[y[i]][f];
        for (int a = 0; a < NTD; a++) for (int b = 0; b < NTD; b++) S[a * NTD + b] += w[i] * r[a] * r[b];
        tw += w[i];
    }
    for (int a = 0; a < NTD * NTD; a++) S[a] /= tw;
}

static void lda_make(lda_t *m, double mu[NG][NTD], const double *S, double gamma)
{
    double A[NTD * NTD], tr = 0;
    for (int a = 0; a < NTD; a++) tr += S[a * NTD + a];
    for (int a = 0; a < NTD * NTD; a++) A[a] = (1 - gamma) * S[a];
    for (int a = 0; a < NTD; a++) A[a * NTD + a] += gamma * tr / NTD;
    /* Cholesky, then W_c = mu_c A^-1 */
    for (int j = 0; j < NTD; j++) {
        double s = A[j * NTD + j];
        for (int k = 0; k < j; k++) s -= A[j * NTD + k] * A[j * NTD + k];
        A[j * NTD + j] = sqrt(s);
        for (int r = j + 1; r < NTD; r++) {
            double x = A[r * NTD + j];
            for (int k = 0; k < j; k++) x -= A[r * NTD + k] * A[j * NTD + k];
            A[r * NTD + j] = x / A[j * NTD + j];
        }
    }
    memcpy(m->Lc, A, sizeof A);
    memcpy(m->mu, mu, sizeof m->mu);
    for (int c = 0; c < NG; c++) {
        double v[NTD];
        for (int a = 0; a < NTD; a++) { double x = mu[c][a]; for (int k = 0; k < a; k++) x -= A[a * NTD + k] * v[k]; v[a] = x / A[a * NTD + a]; }
        for (int a = NTD; a-- > 0;) { double x = v[a]; for (int k = a + 1; k < NTD; k++) x -= A[k * NTD + a] * m->W[c][k]; m->W[c][a] = x / A[a * NTD + a]; }
        double s = 0;
        for (int a = 0; a < NTD; a++) s += m->W[c][a] * mu[c][a];
        m->b[c] = -0.5 * s;
    }
}

/* z-score statistics over all decisions of the given trials */
static void td_stats(int day, const trial_t *tr, int n, double *mu, double *sd)
{
    double s1[NTD] = {0}, s2[NTD] = {0};
    size_t cnt = 0;
    for (int i = 0; i < n; i++) {
        const float *td = TD + TIDX(day, tr[i].g, tr[i].t) * NDEC * NTD;
        for (int k = 0; k < NDEC; k++, cnt++) for (int f = 0; f < NTD; f++) { s1[f] += td[k * NTD + f]; s2[f] += (double)td[k * NTD + f] * td[k * NTD + f]; }
    }
    for (int f = 0; f < NTD; f++) { mu[f] = s1[f] / cnt; sd[f] = sqrt(fmax(s2[f] / cnt - mu[f] * mu[f], 0)) + 1e-9; }
}

/* collect z-scored TD rows */
static size_t td_rows(int day, const trial_t *tr, int n, const double *mu, const double *sd, double *X, int *y)
{
    size_t r = 0;
    for (int i = 0; i < n; i++) {
        const float *td = TD + TIDX(day, tr[i].g, tr[i].t) * NDEC * NTD;
        for (int k = 0; k < NDEC; k++, r++) {
            for (int f = 0; f < NTD; f++) X[r * NTD + f] = (td[k * NTD + f] - mu[f]) / sd[f];
            y[r] = tr[i].g;
        }
    }
    return r;
}

/* ---------------------------------------------------------------- scoring with a causal vote */
static int vote_push(int *hist, int *hn, int K, int pred)
{
    if (K <= 1) return pred;
    for (int i = K - 1; i > 0; i--) hist[i] = hist[i - 1];
    hist[0] = pred;
    if (*hn < K) (*hn)++;
    int cnt[NG] = {0}, best = 0, arg = 0;
    for (int i = 0; i < *hn; i++) cnt[hist[i]]++;
    for (int c = 0; c < NG; c++) if (cnt[c] > best) { best = cnt[c]; arg = c; }
    return cnt[pred] == best ? pred : arg;              /* ties go to the latest decision */
}

typedef struct { double mu_[NTD], sd_[NTD]; lda_t m; } lda_model;

static int lda_predict(const lda_model *L, const float *td)
{
    double best = -INFINITY;
    int arg = 0;
    double x[NTD];
    for (int f = 0; f < NTD; f++) x[f] = (td[f] - L->mu_[f]) / L->sd_[f];
    for (int c = 0; c < NG; c++) {
        double s = L->m.b[c];
        for (int f = 0; f < NTD; f++) s += L->m.W[c][f] * x[f];
        if (s > best) { best = s; arg = c; }
    }
    return arg;
}

/* ---------------------------------------------------------------- reservoir input normalization */
static void fr_stats(int day, const trial_t *tr, int n, double *mu, double *sd)
{
    double s1[NIN] = {0}, s2[NIN] = {0};
    size_t cnt = 0;
    for (int i = 0; i < n; i++) {
        const float *fr = FR + TIDX(day, tr[i].g, tr[i].t) * NFR * NIN;
        for (int k = 0; k < NFR; k++, cnt++) for (int f = 0; f < NIN; f++) { s1[f] += fr[k * NIN + f]; s2[f] += (double)fr[k * NIN + f] * fr[k * NIN + f]; }
    }
    for (int f = 0; f < NIN; f++) { mu[f] = s1[f] / cnt; sd[f] = sqrt(fmax(s2[f] / cnt - mu[f] * mu[f], 0)) + 1e-9; }
}

static void norm_frames(const float *fr, int n, const double *mu, const double *sd, double *out)
{
    for (int k = 0; k < n; k++) for (int f = 0; f < NIN; f++) out[k * NIN + f] = (fr[k * NIN + f] - mu[f]) / sd[f];
}

/* stream trials through the reservoir from a zero state; at every decision frame call fn with the scores.
 * learn != 0 sends the decision row with its truth (collected by the personal accumulator). */
typedef void (*dec_fn)(void *ctx, int trial, int k, const double *scores);

static void esn_stream(resvc *c, int32_t id, int day, const trial_t *tr, int n, const double *mu, const double *sd, int learn, dec_fn fn, void *ctx)
{
    static double u[NFR * NIN], y[NFR * NG];
    double truth[NG];
    check(resvc_reset(c, id), "reset");
    for (int i = 0; i < n; i++) {
        norm_frames(FR + TIDX(day, tr[i].g, tr[i].t) * NFR * NIN, NFR, mu, sd, u);
        int f = 0;
        for (int k = 0; k < NDEC; k++) {
            int df = (500 + k * STEP) / FRAME - 1;           /* decision frame */
            if (df > f) check(resvc_run(c, id, (size_t)(df - f), u + f * NIN, NULL, y, 0), "run");
            memset(truth, 0, sizeof truth);
            truth[tr[i].g] = 1;
            check(resvc_run(c, id, 1, u + df * NIN, learn ? truth : NULL, y, 0), "run");
            if (fn) fn(ctx, i, k, y);
            f = df + 1;
        }
        if (f < NFR) check(resvc_run(c, id, (size_t)(NFR - f), u + f * NIN, NULL, y, 0), "run");
    }
}

/* create the reservoir in resvd and train it on the day-1 stream; readout from the training statistics */
static int32_t esn_train(resvc *c, const trial_t *train, int ntr, const double *mu1, const double *sd1, double *solve_ms, const char *suffix)
{
    resv_config cfg;
    resv_config_default(&cfg);
    cfg.n_inputs = NIN; cfg.n_outputs = NG; cfg.size = 1000; cfg.leak_rate = 0.3; cfg.leak_min = 0.01;
    cfg.input_scaling = 1.0; cfg.spectral_radius = 0.5; cfg.washout = 0; cfg.ridge_lambda = 1e-6; cfg.seed = 42;
    int32_t id;
    check(resvc_create(c, &cfg, *suffix ? "grip reservoir (open set)" : "grip reservoir", &id), "create");
    char model[32];
    snprintf(model, sizeof model, "grip-p%d%s", P.participant, suffix);
    if (!retrain && resvc_load(c, id, model) == 0) {
        printf("loaded saved model %s from the resvd model store\n", model);
        *solve_ms = 0;
        return id;
    }
    check(resvc_status(c, id, "training on day 1"), "status");
    check(resvc_personal(c, id, RESV_PERS_KEEP_BASE, 0, NULL), "keep base");
    check(resvc_train_begin(c, id), "train begin");
    check(resvc_reset(c, id), "reset");
    static double u[(NFR + 32) * NIN], ut[NFR * NIN];
    double tgt[NG];
    int carry = 0;                                   /* frames left over from the previous trial */
    for (int i = 0; i < ntr; i++) {
        norm_frames(FR + TIDX(0, train[i].g, train[i].t) * NFR * NIN, NFR, mu1, sd1, ut);
        int f = 0;
        for (int k = 0; k < NDEC; k++) {
            int df = (500 + k * STEP) / FRAME - 1;
            int len = df - f + 1;
            memcpy(u + carry * NIN, ut + f * NIN, (size_t)len * NIN * sizeof *u);
            memset(tgt, 0, sizeof tgt);
            tgt[train[i].g] = 1;
            check(resvc_train_last(c, id, (size_t)(carry + len), u, tgt), "train");
            carry = 0;
            f = df + 1;
        }
        carry = NFR - f;
        memcpy(u, ut + f * NIN, (size_t)carry * NIN * sizeof *u);
        resvc_report(c, id, "train_progress", (i + 1.0) / ntr);
        if (progress_id) resvc_report(c, progress_id, "train_progress", (i + 1.0) / ntr);
    }
    double fin_ms;
    check(resvc_train_finish(c, id, &fin_ms), "train finish");
    check(resvc_personal2(c, id, RESV_PERS_POOL, 0, ESN_RIDGE, solve_ms), "solve");
    check(resvc_personal(c, id, RESV_PERS_BASELINE, 0, NULL), "baseline");
    int sv = resvc_save(c, id, model);
    if (sv) fprintf(stderr, "resv-grip: could not save model %s: %s\n", model, resvc_strerror(sv));
    else printf("saved model %s to the resvd model store\n", model);
    return id;
}

/* ---------------------------------------------------------------- bench */
typedef struct { const trial_t *tr; int hits, total; int *per; } acc_ctx;   /* per: hits per trial, or NULL */
static FILE *trials_out;

static void esn_acc(void *ctx, int trial, int k, const double *s)
{
    acc_ctx *a = ctx;
    (void)k;
    int arg = 0;
    for (int c2 = 1; c2 < NG; c2++) if (s[c2] > s[arg]) arg = c2;
    a->hits += arg == a->tr[trial].g;
    if (a->per) a->per[trial] += arg == a->tr[trial].g;
    a->total++;
}

static double lda_acc(const lda_model *L, int day, const trial_t *tr, int n, int *per)
{
    int hist[K_LDA], hn = 0, hits = 0, total = 0;
    for (int i = 0; i < n; i++) {
        const float *td = TD + TIDX(day, tr[i].g, tr[i].t) * NDEC * NTD;
        for (int k = 0; k < NDEC; k++) {
            int p = vote_push(hist, &hn, K_LDA, lda_predict(L, td + k * NTD));
            hits += p == tr[i].g;
            if (per) per[i] += p == tr[i].g;
            total++;
        }
    }
    return (double)hits / total;
}

#define TEACH_K 77                  /* decisions in the first 4 s of a repetition (sample 500 + 100k <= 8192) */

/* teach: grips added from the first 4 s of repetition 1 on cal_day, weighted so each counts as much as a known grip */
static void lda_train(lda_model *L, const trial_t *tr, int n, const trial_t *cal, int nc, int cal_day, const int *teach, int nteach)
{
    size_t n0 = (size_t)n * NDEC, n1 = (size_t)nc * NDEC, n2 = (size_t)nteach * TEACH_K;
    double *X = malloc((n0 + n1 + n2) * NTD * sizeof *X), *w = malloc((n0 + n1 + n2) * sizeof *w), *S = malloc(NTD * NTD * sizeof *S);
    int *y = malloc((n0 + n1 + n2) * sizeof *y);
    double mu[NG][NTD];
    td_stats(0, tr, n, L->mu_, L->sd_);
    td_rows(0, tr, n, L->mu_, L->sd_, X, y);
    for (size_t i = 0; i < n0; i++) w[i] = 1;
    if (nc) {
        /* new day: calibration and test features z-scored with the calibration statistics */
        double cmu[NTD], csd[NTD];
        td_stats(cal_day, cal, nc, cmu, csd);
        td_rows(cal_day, cal, nc, cmu, csd, X + n0 * NTD, y + n0);
        double wc = POOL_ALPHA_LDA * (double)n0 / n1 / NT;
        for (size_t i = n0; i < n0 + n1; i++) w[i] = wc;
        memcpy(L->mu_, cmu, sizeof cmu);
        memcpy(L->sd_, csd, sizeof csd);
        /* taught grips: full-matched weight (a known grip's day-1 rows plus its calibration rows) */
        double wt = (NT * (double)NDEC + wc * NDEC) / TEACH_K;
        for (int j = 0; j < nteach; j++) {
            const float *td = TD + TIDX(cal_day, teach[j], 0) * NDEC * NTD;
            for (int k = 0; k < TEACH_K; k++) {
                size_t r = n0 + n1 + (size_t)j * TEACH_K + k;
                for (int f = 0; f < NTD; f++) X[r * NTD + f] = (td[k * NTD + f] - cmu[f]) / csd[f];
                y[r] = teach[j];
                w[r] = wt;
            }
        }
    } else n2 = 0;
    lda_stats(X, y, w, n0 + n1 + n2, mu, S);
    lda_make(&L->m, mu, S, LDA_GAMMA);
    free(X); free(w); free(S); free(y);
}


/* ---------------------------------------------------------------- open set: untaught grips, teaching, rejection
 * The open-set model is trained on day 1 without the untaught grips. On a new day it is calibrated on the known
 * grips, then each untaught grip can be taught from one 4 s hold (repetition 1 of that day; the reservoir state is
 * reset first). Both decoders hold still when the distance to the nearest known grip is not clearly smaller than
 * to the second nearest: d1 / d2 above the locked cut-off (explore/README.md, "Rejection threshold"). */
static int untaught[NG];
static const double ESN_CUT = 0.746, LDA_CUT = 0.962;

static void chol_inplace(double *A, int n)
{
    for (int j = 0; j < n; j++) {
        double s = A[j * n + j];
        for (int k = 0; k < j; k++) s -= A[j * n + k] * A[j * n + k];
        A[j * n + j] = sqrt(fmax(s, 1e-300));
        for (int r = j + 1; r < n; r++) {
            double x = A[r * n + j];
            for (int k = 0; k < j; k++) x -= A[r * n + k] * A[j * n + k];
            A[r * n + j] = x / A[j * n + j];
        }
    }
}

/* |L^-1 r|^2 for lower-triangular L (n x n) */
static double maha(const double *Lc, int n, const double *r)
{
    double v[NTD], d = 0;
    for (int a = 0; a < n; a++) {
        double x = r[a];
        for (int k = 0; k < a; k++) x -= Lc[a * n + k] * v[k];
        v[a] = x / Lc[a * n + a];
        d += v[a] * v[a];
    }
    return d;
}

/* LDA over the known grips: nearest class in Mahalanobis distance (the LDA decision), d1 and d1 / d2 */
static int lda_decide(const lda_model *L, const int *known, const float *td, double *d1o, double *ratio)
{
    double x[NTD], r[NTD], d1 = INFINITY, d2 = INFINITY;
    int arg = -1;
    for (int f = 0; f < NTD; f++) x[f] = (td[f] - L->mu_[f]) / L->sd_[f];
    for (int c = 0; c < NG; c++) {
        if (!known[c]) continue;
        for (int f = 0; f < NTD; f++) r[f] = x[f] - L->m.mu[c][f];
        double d = maha(L->m.Lc, NTD, r);
        if (d < d1) { d2 = d1; d1 = d; arg = c; } else if (d < d2) d2 = d;
    }
    *d1o = d1; *ratio = d1 / d2;
    return arg;
}

/* the reservoir's score: Mahalanobis distance in readout-output space (class output means and pooled covariance
 * of the outputs on the weighted training rows, from resvd), over the known grips */
typedef struct { int k, cls[NG]; double mu[NG][NG], Lc[NG * NG]; } rej_t;

static void rej_build(resvc *c, int32_t id, const int *known, rej_t *R)
{
    double n[NG], mu[NG * NG], S[NG * NG], A[NG * NG], tr = 0;
    check(resvc_outstats(c, id, n, mu, S), "outstats");
    R->k = 0;
    for (int g = 0; g < NG; g++) if (known[g] && n[g] > 0) R->cls[R->k++] = g;
    int k = R->k;
    for (int a = 0; a < k; a++) {
        for (int b = 0; b < k; b++) { R->mu[a][b] = mu[R->cls[a] * NG + R->cls[b]]; A[a * k + b] = 0.99 * S[R->cls[a] * NG + R->cls[b]]; }
        tr += S[R->cls[a] * NG + R->cls[a]];
    }
    for (int a = 0; a < k; a++) A[a * k + a] += 0.01 * tr / k;
    chol_inplace(A, k);
    memcpy(R->Lc, A, (size_t)k * k * sizeof *A);
}

/* decision = largest output among the known grips; d1 and d1 / d2 from the output-space distances */
static int esn_decide(const rej_t *R, const double *y, double *d1o, double *ratio)
{
    double yk[NG], r[NG], d1 = INFINITY, d2 = INFINITY;
    int arg = R->cls[0];
    for (int a = 0; a < R->k; a++) { yk[a] = y[R->cls[a]]; if (y[R->cls[a]] > y[arg]) arg = R->cls[a]; }
    for (int a = 0; a < R->k; a++) {
        for (int b = 0; b < R->k; b++) r[b] = yk[b] - R->mu[a][b];
        double d = maha(R->Lc, R->k, r);
        if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) d2 = d;
    }
    *d1o = d1; *ratio = d1 / d2;
    return arg;
}

/* stream the first 4 s of repetition 1 of grip g on this day from a reset reservoir state, collecting the
   decision rows (weight w each) into resvd's accumulator */
static void esn_teach(resvc *c, int32_t id, int day, int g, const double *mu, const double *sd, double w)
{
    static double u[NFR * NIN], y[NFR * NG];
    double truth[NG] = {0};
    truth[g] = 1;
    norm_frames(FR + TIDX(day, g, 0) * NFR * NIN, NFR, mu, sd, u);
    check(resvc_reset(c, id), "reset");
    check(resvc_personal(c, id, RESV_PERS_LEARN_ON, w, NULL), "learn");
    int f = 0;
    for (int k = 0; k < TEACH_K; k++) {
        int df = (500 + k * STEP) / FRAME - 1;
        if (df > f) check(resvc_run(c, id, (size_t)(df - f), u + f * NIN, NULL, y, 0), "run");
        check(resvc_run(c, id, 1, u + df * NIN, truth, y, 0), "run");
        f = df + 1;
    }
    check(resvc_personal(c, id, RESV_PERS_LEARN_OFF, 0, NULL), "learn off");
}

/* calibration weight of each collected reservoir row and the weight of each taught row */
static double esn_cal_w(int ntr, int nc) { return POOL_ALPHA_ESN * ((double)ntr * NDEC / NT) / ((double)nc * NDEC); }
static double esn_teach_w(int ntr, int nc) { return (NT * (double)NDEC + esn_cal_w(ntr, nc) * NDEC) / TEACH_K; }

static int filter_known(trial_t *tr, int n)
{
    int m = 0;
    for (int i = 0; i < n; i++) if (!untaught[tr[i].g]) tr[m++] = tr[i];
    return m;
}

typedef struct { int g; int pe, pl; double de, dl, re, rl; } odec_t;    /* one decision of both decoders */
typedef struct { const trial_t *tr; const rej_t *R; odec_t *out; long n; } oacc_ctx;

static void esn_open_cb(void *ctx, int trial, int k, const double *s)
{
    oacc_ctx *a = ctx;
    (void)k;
    odec_t *o = &a->out[a->n++];
    o->g = a->tr[trial].g;
    o->pe = esn_decide(a->R, s, &o->de, &o->re);
}

typedef struct { double v; int pos; } rk_t;
static int rk_cmp(const void *a, const void *b) { double x = ((const rk_t *)a)->v, y = ((const rk_t *)b)->v; return (x > y) - (x < y); }

/* AUROC of known (score higher = more known) vs unknown */
static double auroc(const odec_t *o, long n, const int *known, int esn)
{
    rk_t *r = malloc((size_t)n * sizeof *r);
    long np = 0, nn = 0;
    long m = 0;
    for (long i = 0; i < n; i++) {
        if (o[i].g == NG - 1) continue;                     /* rest excluded, as in the GRABMyo study */
        r[m].v = -(esn ? o[i].de : o[i].dl); r[m].pos = known[o[i].g]; np += r[m].pos; nn += !r[m].pos; m++;
    }
    n = m;
    qsort(r, (size_t)n, sizeof *r, rk_cmp);
    double sum = 0;
    for (long i = 0; i < n;) {
        long j = i;
        while (j < n && r[j].v == r[i].v) j++;
        double rank = (i + j + 1) / 2.0;                    /* average 1-based rank of the tie group */
        for (long k = i; k < j; k++) if (r[k].pos) sum += rank;
        i = j;
    }
    free(r);
    return np && nn ? (sum - np * (np + 1) / 2.0) / ((double)np * nn) : NAN;
}

static void open_eval(resvc *c, int32_t id, int day, const trial_t *test, int nt, const double *cmu, const double *csd,
                      const lda_model *L, const int *known, const int *focus, const char *phase)
{
    rej_t R;
    rej_build(c, id, known, &R);
    odec_t *o = malloc((size_t)nt * NDEC * sizeof *o);
    oacc_ctx a = {test, &R, o, 0};
    esn_stream(c, id, day, test, nt, cmu, csd, 0, esn_open_cb, &a);
    int hist[K_LDA], hn = 0;
    long q = 0;
    for (int i = 0; i < nt; i++) {
        const float *td = TD + TIDX(day, test[i].g, test[i].t) * NDEC * NTD;
        for (int k = 0; k < NDEC; k++, q++) o[q].pl = vote_push(hist, &hn, K_LDA, lda_decide(L, known, td + k * NTD, &o[q].dl, &o[q].rl));
    }
    /* known grips (not in focus), focus grips (the ones just taught), unknown grips */
    long nk = 0, nf = 0, nu = 0, hit[2][2] = {{0}}, acc[2][2] = {{0}}, accok[2][2] = {{0}}, ufire[2] = {0};
    for (long i = 0; i < q; i++) {
        int g = o[i].g, grp = !known[g] ? 2 : (focus && focus[g]) ? 1 : 0;
        if (g == NG - 1) continue;                           /* movement decisions only */
        int p[2] = {o[i].pe, o[i].pl};
        double r[2] = {o[i].re, o[i].rl}, cut[2] = {ESN_CUT, LDA_CUT};
        if (grp == 2) nu++; else if (grp == 1) nf++; else nk++;
        for (int m = 0; m < 2; m++) {
            int ok = r[m] <= cut[m];
            if (grp == 2) { ufire[m] += ok; continue; }
            hit[grp][m] += p[m] == g; acc[grp][m] += ok; accok[grp][m] += ok && p[m] == g;
        }
    }
    printf("  day %d %-10s (movement decisions)", day + 1, phase);
    const char *nm[2] = {"reservoir", "LDA"};
    for (int m = 0; m < 2; m++) {
        printf(" | %s: known %5.1f%% (accepted %5.1f%%, of them right %5.1f%%)", nm[m], 100.0 * hit[0][m] / nk, 100.0 * acc[0][m] / nk,
               100.0 * accok[0][m] / (acc[0][m] ? acc[0][m] : 1));
        if (nf) printf(", taught %5.1f%% (accepted %5.1f%%)", 100.0 * hit[1][m] / nf, 100.0 * acc[1][m] / nf);
        if (nu) printf(", untaught fires %5.1f%%, AUROC %.3f", 100.0 * ufire[m] / nu, auroc(o, q, known, m == 0));
    }
    printf("\n");
    free(o);
}

static void esn_stream_collect(resvc *c, int32_t id, int day, const trial_t *tr, int n, const double *mu, const double *sd, double (*Y)[NG], long *q)
{
    static double u[NFR * NIN], y[NFR * NG];
    check(resvc_reset(c, id), "reset");
    for (int i = 0; i < n; i++) {
        norm_frames(FR + TIDX(day, tr[i].g, tr[i].t) * NFR * NIN, NFR, mu, sd, u);
        int f = 0;
        for (int k = 0; k < NDEC; k++) {
            int df = (500 + k * STEP) / FRAME - 1;
            if (df > f) check(resvc_run(c, id, (size_t)(df - f), u + f * NIN, NULL, y, 0), "run");
            check(resvc_run(c, id, 1, u + df * NIN, NULL, y, 0), "run");
            memcpy(Y[(*q)++], y, NG * sizeof *y);
            f = df + 1;
        }
        if (f < NFR) check(resvc_run(c, id, (size_t)(NFR - f), u + f * NIN, NULL, y, 0), "run");
    }
}

static void bench_open(resvc *c)
{
    int known[NG];
    for (int g = 0; g < NG; g++) known[g] = !untaught[g];
    trial_t train[NG * NT], cal[NG], test[NG * NT];
    int ntr = filter_known(train, make_stream(train, 0, NT, 1));
    lda_model L0, L1;
    lda_train(&L0, train, ntr, NULL, 0, 0, NULL, 0);
    double mu1[NIN], sd1[NIN], ms;
    fr_stats(0, train, ntr, mu1, sd1);
    double t0 = now_s();
    int32_t id = esn_train(c, train, ntr, mu1, sd1, &ms, "-open");
    printf("open set: participant %d, untaught:", P.participant);
    for (int g = 0; g < NG; g++) if (untaught[g]) printf(" %s;", P.names[g]);
    printf(" trained in %.1f s; ratio cut-offs reservoir %.3f, LDA %.3f\n", now_s() - t0, ESN_CUT, LDA_CUT);
    if (getenv("RESV_CHECK")) {
        /* resvd's output statistics (training only) vs the outputs on the day-1 training rows, recomputed */
        double n[NG], mu[NG * NG], S[NG * NG], emu[NG * NG] = {0}, eS[NG * NG] = {0}, en[NG] = {0};
        check(resvc_personal(c, id, RESV_PERS_REVERT, 0, NULL), "revert");
        check(resvc_outstats(c, id, n, mu, S), "outstats");
        static double Y[NG * NT * NDEC][NG];
        long q = 0;
        esn_stream_collect(c, id, 0, train, ntr, mu1, sd1, Y, &q);
        int ys[NG * NT * NDEC];
        for (int i = 0, r = 0; i < ntr; i++) for (int k = 0; k < NDEC; k++, r++) ys[r] = train[i].g;
        for (long r = 0; r < q; r++) { en[ys[r]]++; for (int a = 0; a < NG; a++) emu[ys[r] * NG + a] += Y[r][a]; }
        for (int g = 0; g < NG; g++) for (int a = 0; a < NG; a++) emu[g * NG + a] /= en[g] > 0 ? en[g] : 1;
        for (long r = 0; r < q; r++) for (int a = 0; a < NG; a++) for (int b = 0; b < NG; b++)
            eS[a * NG + b] += (Y[r][a] - emu[ys[r] * NG + a]) * (Y[r][b] - emu[ys[r] * NG + b]) / q;
        double dn = 0, dm = 0, ds = 0, sm = 0, ss = 0;
        for (int g = 0; g < NG; g++) dn = fmax(dn, fabs(n[g] - en[g]));
        for (int a = 0; a < NG * NG; a++) { dm = fmax(dm, fabs(mu[a] - emu[a])); ds = fmax(ds, fabs(S[a] - eS[a])); sm = fmax(sm, fabs(emu[a])); ss = fmax(ss, fabs(eS[a])); }
        printf("  check: class weights max diff %.2g; output means max diff %.2g (scale %.2g); covariance max diff %.2g (scale %.2g)\n", dn, dm, sm, ds, ss);
    }
    for (int d = 1; d < P.ndays; d++) {
        int nc = filter_known(cal, make_stream(cal, 0, 1, 10 + d)), nt = make_stream(test, 1, NT, 20 + d);
        double cmu[NIN], csd[NIN];
        fr_stats(d, cal, nc, cmu, csd);
        lda_train(&L1, train, ntr, cal, nc, d, NULL, 0);
        check(resvc_personal(c, id, RESV_PERS_REVERT, 0, NULL), "revert");
        check(resvc_personal(c, id, RESV_PERS_CLEAR, 0, NULL), "clear");
        check(resvc_personal(c, id, RESV_PERS_LEARN_ON, esn_cal_w(ntr, nc), NULL), "learn");
        esn_stream(c, id, d, cal, nc, cmu, csd, 1, NULL, NULL);
        check(resvc_personal(c, id, RESV_PERS_LEARN_OFF, 0, NULL), "learn off");
        check(resvc_personal2(c, id, RESV_PERS_POOL, 1, ESN_RIDGE, &ms), "pool");
        open_eval(c, id, d, test, nt, cmu, csd, &L1, known, NULL, "calibrated");
        /* teach every untaught grip, one at a time */
        int teach[NG], nte = 0, kn2[NG], focus[NG] = {0};
        memcpy(kn2, known, sizeof kn2);
        double t_esn = 0, t_lda = 0;
        for (int g = 0; g < NG; g++) {
            if (!untaught[g]) continue;
            esn_teach(c, id, d, g, cmu, csd, esn_teach_w(ntr, nc));
            check(resvc_personal2(c, id, RESV_PERS_POOL, 1, ESN_RIDGE, &ms), "pool");
            t_esn += ms;
            teach[nte++] = g; kn2[g] = 1; focus[g] = 1;
            double a = now_s();
            lda_train(&L1, train, ntr, cal, nc, d, teach, nte);
            t_lda += (now_s() - a) * 1000;
        }
        open_eval(c, id, d, test, nt, cmu, csd, &L1, kn2, focus, "all taught");
        printf("  day %d teach: reservoir refit %.0f ms per grip in resvd, LDA %.0f ms\n", d + 1, t_esn / nte, t_lda / nte);
    }
    resvc_destroy(c, id);
}

static void bench(resvc *c)
{
    trial_t train[NG * NT], cal[NG], test[NG * NT];
    int ntr = make_stream(train, 0, NT, 1);
    double t0 = now_s();
    /* LDA */
    lda_model L0, L1;
    lda_train(&L0, train, ntr, NULL, 0, 0, NULL, 0);
    double t_lda = now_s() - t0;
    double mu1[NIN], sd1[NIN];
    fr_stats(0, train, ntr, mu1, sd1);
    t0 = now_s();
    double ms;
    int32_t id = esn_train(c, train, ntr, mu1, sd1, &ms, "");
    double t_esn = now_s() - t0;
    printf("participant %d: trained LDA in %.2f s, reservoir in %.1f s (readout solve %.0f ms)\n", P.participant, t_lda, t_esn, ms);
    for (int d = 1; d < P.ndays; d++) {
        int nc = make_stream(cal, 0, 1, 10 + d), nt = make_stream(test, 1, NT, 20 + d);
        int pl0[NG * NT] = {0}, pe0[NG * NT] = {0}, pl1[NG * NT] = {0}, pe1[NG * NT] = {0};
        double a_lda0 = lda_acc(&L0, d, test, nt, pl0);
        acc_ctx a0 = {test, 0, 0, pe0};
        esn_stream(c, id, d, test, nt, mu1, sd1, 0, esn_acc, &a0);
        /* recalibrate */
        lda_train(&L1, train, ntr, cal, nc, d, NULL, 0);
        double a_lda1 = lda_acc(&L1, d, test, nt, pl1);
        double cmu[NIN], csd[NIN];
        fr_stats(d, cal, nc, cmu, csd);
        check(resvc_personal(c, id, RESV_PERS_REVERT, 0, NULL), "revert");
        check(resvc_personal(c, id, RESV_PERS_CLEAR, 0, NULL), "clear");
        check(resvc_personal(c, id, RESV_PERS_LEARN_ON, 0, NULL), "learn");
        esn_stream(c, id, d, cal, nc, cmu, csd, 1, NULL, NULL);
        check(resvc_personal(c, id, RESV_PERS_LEARN_OFF, 0, NULL), "learn off");
        double wc = POOL_ALPHA_ESN * ((double)ntr * NDEC / NT) / ((double)nc * NDEC);
        double rms;
        double t1 = now_s();
        check(resvc_personal2(c, id, RESV_PERS_POOL, wc, ESN_RIDGE, &rms), "pool");
        double t_ref = now_s() - t1;
        acc_ctx a1 = {test, 0, 0, pe1};
        esn_stream(c, id, d, test, nt, cmu, csd, 0, esn_acc, &a1);
        if (trials_out)
            for (int i = 0; i < nt; i++)
                fprintf(trials_out, "%d,%d,%d,%d,%d,%d,%d,%d\n", d + 1, test[i].g, test[i].t + 1, NDEC, pl0[i], pe0[i], pl1[i], pe1[i]);
        printf("day %d  no recalibration: LDA %5.1f%%  reservoir %5.1f%%   recalibrated: LDA %5.1f%%  reservoir %5.1f%%   (refit %.0f ms in resvd, %.0f ms round trip)\n",
               d + 1, a_lda0 * 100, 100.0 * a0.hits / a0.total, a_lda1 * 100, 100.0 * a1.hits / a1.total, rms, t_ref * 1000);
        check(resvc_personal(c, id, RESV_PERS_REVERT, 0, NULL), "revert");
    }
    resvc_destroy(c, id);
}


/* ---------------------------------------------------------------- interactive demo
 * Two decoder sets, switched from the page:
 *   classic  all 17 grips trained on day 1 (instance "grip reservoir", which also carries the page's metrics)
 *   open     the untaught grips left out; they can be taught on the new day, and both decoders hold still
 *            when the nearest known grip is not clearly nearest (instance "grip reservoir (open set)") */
#define NHIST 8
#define HOLD 99                         /* decision code: the decoder holds still */
typedef struct {
    int32_t id;
    int open, cal, ntr, nc, nteach;
    trial_t train[NG * NT], calt[NG];
    lda_model L0, L1, *L;
    double mu1[NIN], sd1[NIN], cmu[NIN], csd[NIN];
    const double *mu, *sd;
    int known[NG], teach[NG];
    rej_t R;
} dec_t;

typedef struct {
    resvc *c;
    int32_t id;                         /* the instance that carries the page's metrics (classic) */
    dec_t dc[2], *X;
    int day;
    int next[NG];                       /* next held-out repetition per grip (1..6) */
    int vhist[K_LDA], vn;
    double hist[NHIST];
    long seq, n, lda_hits, esn_hits, un, un_lda, un_esn;
    double speed, lat_esn, lat_lda, ref_esn, ref_lda;
    int stop, playing, rep;             /* grip and repetition being played (-1 when idle) */
    char pending[RESV_INBOX_SLOTS][RESV_INBOX_LEN];   /* commands that arrived while busy, run in order */
    int pend_head, pend_n;
} demo_t;

static void rep(demo_t *D, const char *k, double v) { resvc_report(D->c, D->id, k, v); }

static void publish(demo_t *D, int busy, double progress)
{
    dec_t *X = D->X;
    rep(D, "seq", D->seq); rep(D, "day", D->day + 1); rep(D, "cal", X->cal); rep(D, "busy", busy); rep(D, "progress", progress);
    rep(D, "n", D->n); rep(D, "lda_hits", D->lda_hits); rep(D, "esn_hits", D->esn_hits);
    rep(D, "lat_esn_us", D->lat_esn); rep(D, "lat_lda_us", D->lat_lda); rep(D, "ref_esn_ms", D->ref_esn); rep(D, "ref_lda_ms", D->ref_lda);
    rep(D, "speed", D->speed); rep(D, "participant", P.participant); rep(D, "prio", prio_got);
    rep(D, "playing", D->playing); rep(D, "rep", D->rep + 1); rep(D, "queued", D->pend_n);
    double km = 0, um = 0;
    for (int g = 0; g < NG; g++) { if (X->known[g]) km += (double)(1 << g); if (untaught[g]) um += (double)(1 << g); }
    rep(D, "mode", X->open); rep(D, "known", km); rep(D, "untaught", um); rep(D, "active_id", X->id); rep(D, "taught", X->nteach);
    rep(D, "un", D->un); rep(D, "un_lda", D->un_lda); rep(D, "un_esn", D->un_esn);
    char k[4] = "h0";
    for (int i = 0; i < NHIST; i++) { k[1] = (char)('0' + i); rep(D, k, D->hist[i]); }
}

static void reset_counts(demo_t *D)
{
    D->n = D->lda_hits = D->esn_hits = D->un = D->un_lda = D->un_esn = 0;
    for (int i = 0; i < NHIST; i++) D->hist[i] = -1;
}

/* while busy: act on "stop" (which also drops anything queued), keep every other command for later */
static void poll_stop(demo_t *D)
{
    char cmd[RESV_INBOX_LEN];
    int got = 0;
    while (!resvc_inbox(D->c, D->id, cmd, &got) && got) {
        if (!strncmp(cmd, "stop", 4)) { D->stop = 1; D->pend_n = 0; }
        else if (D->pend_n < RESV_INBOX_SLOTS) {
            memcpy(D->pending[(D->pend_head + D->pend_n) % RESV_INBOX_SLOTS], cmd, RESV_INBOX_LEN);
            D->pend_n++;
        }
    }
}

static int next_cmd(demo_t *D, char *cmd)
{
    if (D->pend_n) {
        memcpy(cmd, D->pending[D->pend_head], RESV_INBOX_LEN);
        D->pend_head = (D->pend_head + 1) % RESV_INBOX_SLOTS;
        D->pend_n--;
        return 1;
    }
    int got = 0;
    check(resvc_inbox(D->c, D->id, cmd, &got), "inbox");
    return got;
}

/* stream one recorded repetition in real time (scaled by speed). learn: send truth (calibration, teaching);
   maxk: stop after this many decisions (teaching uses the first 4 s) */
static void play(demo_t *D, int g, int t, int learn, double speed, int maxk)
{
    static double u[NFR * NIN], y[NFR * NG];
    dec_t *X = D->X;
    norm_frames(FR + TIDX(D->day, g, t) * NFR * NIN, NFR, X->mu, X->sd, u);
    const float *td = TD + TIDX(D->day, g, t) * NDEC * NTD;
    double truth[NG] = {0};
    truth[g] = 1;
    double t0 = now_s();
    int f = 0;
    D->playing = g; D->rep = t;
    for (int k = 0; k < maxk && !D->stop; k++) {
        int df = (500 + k * STEP) / FRAME - 1;
        double a = now_s();
        if (df > f) check(resvc_run(D->c, X->id, (size_t)(df - f), u + f * NIN, NULL, y, 0), "run");
        check(resvc_run(D->c, X->id, 1, u + df * NIN, learn ? truth : NULL, y, RESV_RUN_EVENT), "run");
        double b = now_s(), d1, ratio;
        int esn, lda;
        if (X->open) {
            esn = esn_decide(&X->R, y, &d1, &ratio);
            if (ratio > ESN_CUT) esn = HOLD;
            int p = lda_decide(X->L, X->known, td + k * NTD, &d1, &ratio);
            lda = vote_push(D->vhist, &D->vn, K_LDA, p);
            if (ratio > LDA_CUT) lda = HOLD;
        } else {
            esn = 0;
            for (int c2 = 1; c2 < NG; c2++) if (y[c2] > y[esn]) esn = c2;
            lda = vote_push(D->vhist, &D->vn, K_LDA, lda_predict(X->L, td + k * NTD));
        }
        double e = now_s();
        f = df + 1;
        if (!learn) {
            D->lat_esn = 0.9 * D->lat_esn + 0.1 * (b - a) * 1e6;
            D->lat_lda = 0.9 * D->lat_lda + 0.1 * (e - b) * 1e6;
            if (X->known[g]) { D->n++; D->lda_hits += lda == g; D->esn_hits += esn == g; }
            else { D->un++; D->un_lda += lda != HOLD; D->un_esn += esn != HOLD; }
            for (int i = NHIST - 1; i > 0; i--) D->hist[i] = D->hist[i - 1];
            D->hist[0] = g * 10000 + lda * 100 + esn;
            D->seq++;
            publish(D, 1, (k + 1.0) / maxk);
        } else if (k % 10 == 0) {
            rep(D, "playing", g);
            if (maxk < NDEC) rep(D, "progress", (k + 1.0) / maxk);
        }
        poll_stop(D);
        /* pace: decision k ends at sample 500 + 100k of the 5 s repetition */
        double due = t0 + (500.0 + k * STEP) / P.fs / speed, now = now_s();
        if (due > now) { struct timespec ts = {(time_t)(due - now), (long)((due - now - (time_t)(due - now)) * 1e9)}; nanosleep(&ts, NULL); }
    }
    if (maxk == NDEC && f < NFR && !D->stop) check(resvc_run(D->c, X->id, (size_t)(NFR - f), u + f * NIN, NULL, y, 0), "run");
    D->playing = -1;
}

static void base_known(dec_t *X)
{
    for (int g = 0; g < NG; g++) X->known[g] = !(X->open && untaught[g]);
    X->nteach = 0;
}

static void uncalibrated(demo_t *D)
{
    dec_t *X = D->X;
    check(resvc_personal(D->c, X->id, RESV_PERS_REVERT, 0, NULL), "revert");
    X->L = &X->L0; X->mu = X->mu1; X->sd = X->sd1; X->cal = 0;
    base_known(X);
    if (X->open) rej_build(D->c, X->id, X->known, &X->R);
    reset_counts(D);
}

static void calibrate(demo_t *D)
{
    dec_t *X = D->X;
    X->nc = make_stream(X->calt, 0, 1, 10 + D->day);
    if (X->open) X->nc = filter_known(X->calt, X->nc);
    base_known(X);
    fr_stats(D->day, X->calt, X->nc, X->cmu, X->csd);
    check(resvc_personal(D->c, X->id, RESV_PERS_REVERT, 0, NULL), "revert");
    check(resvc_personal(D->c, X->id, RESV_PERS_CLEAR, 0, NULL), "clear");
    /* classic: weight applied at the solve; open: per collected row, so taught rows can carry their own weight */
    check(resvc_personal(D->c, X->id, RESV_PERS_LEARN_ON, X->open ? esn_cal_w(X->ntr, X->nc) : 0, NULL), "learn");
    check(resvc_status(D->c, D->id, X->open ? "calibrating: one repetition of each known grip" : "calibrating: one repetition of each grip"), "status");
    X->mu = X->cmu; X->sd = X->csd;
    for (int i = 0; i < X->nc && !D->stop; i++) {
        publish(D, 2, (double)i / X->nc);
        play(D, X->calt[i].g, X->calt[i].t, 1, D->speed * 8, NDEC);
    }
    check(resvc_personal(D->c, X->id, RESV_PERS_LEARN_OFF, 0, NULL), "learn off");
    if (D->stop) { uncalibrated(D); return; }
    check(resvc_status(D->c, D->id, "recalibrating: refitting both decoders"), "status");
    publish(D, 3, 1);
    double wc = X->open ? 1 : esn_cal_w(X->ntr, X->nc);
    check(resvc_personal2(D->c, X->id, RESV_PERS_POOL, wc, ESN_RIDGE, &D->ref_esn), "pool");
    double a = now_s();
    lda_train(&X->L1, X->train, X->ntr, X->calt, X->nc, D->day, NULL, 0);
    D->ref_lda = (now_s() - a) * 1000;
    X->L = &X->L1; X->cal = 1;
    if (X->open) rej_build(D->c, X->id, X->known, &X->R);
    reset_counts(D);
    char st[RESV_TEXT_LEN];
    snprintf(st, sizeof st, "day %d, recalibrated (reservoir refit %.0f ms)", D->day + 1, D->ref_esn);
    resvc_status(D->c, D->id, st);
}

/* open set: add grip g from the first 4 s of its repetition 1 on this day, both decoders */
static void teach(demo_t *D, int g)
{
    dec_t *X = D->X;
    if (!X->open || !X->cal || X->known[g]) return;
    char st[RESV_TEXT_LEN];
    snprintf(st, sizeof st, "teaching %s: one 4 s hold", P.names[g]);
    resvc_status(D->c, D->id, st);
    publish(D, 4, 0);
    check(resvc_reset(D->c, X->id), "reset");                /* teach from a fresh state */
    check(resvc_personal(D->c, X->id, RESV_PERS_LEARN_ON, esn_teach_w(X->ntr, X->nc), NULL), "learn");
    play(D, g, 0, 1, D->speed, TEACH_K);
    check(resvc_personal(D->c, X->id, RESV_PERS_LEARN_OFF, 0, NULL), "learn off");
    if (D->stop) { calibrate(D); return; }                   /* drop the partial hold: back to the calibrated model */
    publish(D, 3, 1);
    check(resvc_personal2(D->c, X->id, RESV_PERS_POOL, 1, ESN_RIDGE, &D->ref_esn), "pool");
    X->teach[X->nteach++] = g;
    X->known[g] = 1;
    double a = now_s();
    lda_train(&X->L1, X->train, X->ntr, X->calt, X->nc, D->day, X->teach, X->nteach);
    D->ref_lda = (now_s() - a) * 1000;
    rej_build(D->c, X->id, X->known, &X->R);
    snprintf(st, sizeof st, "taught %s (reservoir refit %.0f ms)", P.names[g], D->ref_esn);
    resvc_status(D->c, D->id, st);
}

/* Run the decoding loop as a real-time thread. resvd's thread then runs each reservoir step at this
   priority too (QNX message passing lends the client's priority), above the dashboard's threads. */
static void set_realtime(void)
{
    struct sched_param sp = { .sched_priority = prio };
    int policy, st = prio > 0 ? pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) : 0;
    if (st) fprintf(stderr, "resv-grip: SCHED_FIFO priority %d not available (%s); running at the default priority\n", prio, strerror(st));
    if (pthread_getschedparam(pthread_self(), &policy, &sp) == 0) prio_got = sp.sched_priority;
    printf("decoding at priority %d%s\n", prio_got, policy == SCHED_FIFO ? " (SCHED_FIFO)" : "");
}

static void dec_init(resvc *c, dec_t *X, int open)
{
    X->open = open;
    X->ntr = make_stream(X->train, 0, NT, 1);
    if (open) X->ntr = filter_known(X->train, X->ntr);
    lda_train(&X->L0, X->train, X->ntr, NULL, 0, 0, NULL, 0);
    fr_stats(0, X->train, X->ntr, X->mu1, X->sd1);
    double ms;
    X->id = esn_train(c, X->train, X->ntr, X->mu1, X->sd1, &ms, open ? "-open" : "");
    X->L = &X->L0; X->mu = X->mu1; X->sd = X->sd1;
    base_known(X);
    if (open) rej_build(c, X->id, X->known, &X->R);
}

static void demo(resvc *c, double speed)
{
    static demo_t D;
    D.c = c; D.speed = speed; D.playing = -1;
    dec_init(c, &D.dc[0], 0);
    D.id = D.dc[0].id;
    D.X = &D.dc[0];
    resvc_status(c, D.id, "training the open-set decoders on day 1");
    resvc_report(c, D.id, "train_progress", 0);
    progress_id = D.id;
    dec_init(c, &D.dc[1], 1);
    progress_id = 0;
    D.day = 1;
    for (int g = 0; g < NG; g++) D.next[g] = 1;
    D.X = &D.dc[1]; uncalibrated(&D);
    D.X = &D.dc[0]; uncalibrated(&D);
    set_realtime();
    resvc_status(c, D.id, "day 2, not recalibrated");
    publish(&D, 0, 0);
    printf("grip demo ready: instances %d (classic) and %d (open set), participant %d (dashboard: Grip Lab)\n", D.dc[0].id, D.dc[1].id, P.participant);
    fflush(stdout);
    uint64_t rs = 12345;
    for (const char *q = script; q && *q && D.pend_n < RESV_INBOX_SLOTS;) {
        const char *e = strchr(q, ';');
        size_t len = e ? (size_t)(e - q) : strlen(q);
        if (len >= RESV_INBOX_LEN) len = RESV_INBOX_LEN - 1;
        memcpy(D.pending[D.pend_n], q, len);
        D.pending[D.pend_n++][len] = 0;
        q = e ? e + 1 : q + len;
    }
    for (;;) {
        char cmd[RESV_INBOX_LEN];
        if (!next_cmd(&D, cmd)) { struct timespec ts = {0, 30000000}; nanosleep(&ts, NULL); continue; }
        if (!strcmp(cmd, "quit")) break;
        D.stop = 0;
        int a = 0;
        double x = 0;
        char st[RESV_TEXT_LEN];
        if (sscanf(cmd, "grip:%d", &a) == 1 && a >= 0 && a < NG) {
            play(&D, a, D.next[a], 0, D.speed, NDEC);
            D.next[a] = D.next[a] % 6 + 1;
        } else if (sscanf(cmd, "random:%d", &a) == 1) {
            for (int i = 0; i < a && !D.stop; i++) {
                rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
                int g = (int)(rs % NG);
                play(&D, g, D.next[g], 0, D.speed, NDEC);
                D.next[g] = D.next[g] % 6 + 1;
            }
        } else if (sscanf(cmd, "teach:%d", &a) == 1 && a >= 0 && a < NG) {
            teach(&D, a);
        } else if (sscanf(cmd, "day:%d", &a) == 1 && a >= 2 && a <= P.ndays) {
            D.day = a - 1;
            dec_t *keep = D.X;
            D.X = &D.dc[1 - (keep == &D.dc[1])]; uncalibrated(&D);
            D.X = keep; uncalibrated(&D);
            snprintf(st, sizeof st, "day %d, not recalibrated", a);
            resvc_status(c, D.id, st);
        } else if (!strncmp(cmd, "mode:", 5)) {
            D.X = &D.dc[!strcmp(cmd + 5, "open")];
            D.vn = 0;
            reset_counts(&D);
            snprintf(st, sizeof st, "day %d, %s, %s", D.day + 1, D.X->open ? "teach and reject" : "all grips trained",
                     D.X->cal ? "recalibrated" : "not recalibrated");
            resvc_status(c, D.id, st);
        } else if (!strcmp(cmd, "calibrate")) {
            calibrate(&D);
        } else if (!strcmp(cmd, "revert")) {
            uncalibrated(&D);
            snprintf(st, sizeof st, "day %d, reverted to day-1 models", D.day + 1);
            resvc_status(c, D.id, st);
        } else if (!strcmp(cmd, "reset")) {
            reset_counts(&D);
        } else if (sscanf(cmd, "speed:%lf", &x) == 1 && x > 0) {
            D.speed = x;
        }
        publish(&D, 0, 0);
        if (script)
            printf("  %-12s mode %d day %d cal %d taught %d | known decisions %ld: LDA %ld, reservoir %ld | untaught decisions %ld: LDA fired %ld, reservoir fired %ld | refit %.0f ms\n",
                   cmd, D.X->open, D.day + 1, D.X->cal, D.X->nteach, D.n, D.lda_hits, D.esn_hits, D.un, D.un_lda, D.un_esn, D.ref_esn);
    }
}

int main(int argc, char **argv)
{
    const char *pack = "datasets/emg-grip-p14.bin";
    int mode_bench = 0, mode_demo = 0, mode_open = 0;
    /* the most typical of 30 seeded draws for participant 14 (closest to the median reservoir - LDA difference in
       rejection AUROC and taught-grip accuracy, days 2 and 3); see docs/grip-lab.md */
    untaught[9] = untaught[10] = untaught[13] = 1;
    double speed = 1;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--pack=", 7)) pack = argv[i] + 7;
        else if (!strcmp(argv[i], "--bench")) mode_bench = 1;
        else if (!strcmp(argv[i], "--demo")) mode_demo = 1;
        else if (!strcmp(argv[i], "--bench-open")) mode_open = 1;
        else if (!strncmp(argv[i], "--untaught=", 11)) {
            memset(untaught, 0, sizeof untaught);
            for (char *q = argv[i] + 11; *q;) { int g = (int)strtol(q, &q, 10); if (g >= 0 && g < NG - 1) untaught[g] = 1; if (*q) q++; }
        }
        else if (!strncmp(argv[i], "--speed=", 8)) speed = atof(argv[i] + 8);
        else if (!strcmp(argv[i], "--retrain")) retrain = 1;
        else if (!strncmp(argv[i], "--script=", 9)) script = argv[i] + 9;
        else if (!strncmp(argv[i], "--prio=", 7)) prio = atoi(argv[i] + 7);
        else if (!strncmp(argv[i], "--trials=", 9)) {
            if (!(trials_out = fopen(argv[i] + 9, "w"))) die("cannot write --trials file");
            fprintf(trials_out, "day,grip,rep,decisions,lda_uncal,esn_uncal,lda_cal,esn_cal\n");
        }
        else { fprintf(stderr, "usage: resv-grip --bench|--bench-open|--demo [--pack=file] [--speed=x] [--retrain] [--trials=file.csv] [--prio=N]\n"); return 2; }
    }
    double t0 = now_s();
    load_pack(pack);
    features();
    printf("pack %s: participant %d, %d days, features in %.1f s\n", pack, P.participant, P.ndays, now_s() - t0);
    resvc *c;
    check(resvc_open(&c), "open");
    if (mode_bench) bench(c);
    else if (mode_open) bench_open(c);
    else if (mode_demo) demo(c, speed);
    resvc_close(c);
    if (trials_out) fclose(trials_out);
    return 0;
}
