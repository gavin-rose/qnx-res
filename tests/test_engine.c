/* Engine tests: run on the dev host and on the QNX target. */
#include "resv.h"
#include "resv_signals.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(cond, ...) do { \
    if (!(cond)) { failures++; printf("  FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

/* Train on [0, ntrain) to predict `horizon` steps ahead; return NRMSE on the next ntest. */
static double horizon_nrmse(resv_config *cfg, const double *s, size_t ntrain, size_t ntest, size_t horizon)
{
    resv *r;
    if (resv_create(cfg, &r) != RESV_OK) return INFINITY;
    resv_train_begin(r);
    for (size_t t = 0; t < ntrain; t++) resv_train_add(r, &s[t], &s[t + horizon]);
    if (resv_train_finish(r) != RESV_OK) { resv_destroy(r); return INFINITY; }

    double *pred = malloc(ntest * sizeof *pred);
    for (size_t t = 0; t < ntest; t++) resv_run(r, &s[ntrain + t], &pred[t]);
    double e = resv_nrmse(pred, &s[ntrain + horizon], ntest, 1);
    free(pred);
    resv_destroy(r);
    return e;
}

static void test_config(void)
{
    printf("config validation\n");
    resv_config c;
    resv_config_default(&c);
    CHECK(resv_config_validate(&c) == RESV_OK, "default config invalid");
    c.leak_rate = 0;
    CHECK(resv_config_validate(&c) == RESV_EINVAL, "leak 0 accepted");
    resv_config_default(&c);
    c.sparsity = 1.0;
    CHECK(resv_config_validate(&c) == RESV_EINVAL, "sparsity 1 accepted");
    resv *r = (resv *)1;
    CHECK(resv_create(&c, &r) == RESV_EINVAL && r == NULL, "create with bad config");
}

static void test_topologies(void)
{
    printf("topologies\n");
    const resv_topology topos[] = {RESV_TOPO_RANDOM, RESV_TOPO_RING, RESV_TOPO_SMALL_WORLD};
    const char *names[] = {"random", "ring", "small-world"};
    for (int i = 0; i < 3; i++) {
        resv_config c;
        resv_config_default(&c);
        c.topology = topos[i];
        resv *r;
        CHECK(resv_create(&c, &r) == RESV_OK, "%s create", names[i]);
        resv_info info;
        resv_get_info(r, &info);
        printf("  %-12s nnz=%-6u rho_raw=%.3f mem=%zu B\n", names[i], info.nnz,
               info.spectral_radius_raw, info.memory_bytes);
        CHECK(info.nnz > 0 && info.spectral_radius_raw > 0, "%s degenerate", names[i]);
        /* state stays bounded under tanh with input */
        double u = 1.0, maxabs = 0;
        for (int t = 0; t < 500; t++) resv_step(r, &u);
        for (uint32_t k = 0; k < c.size; k++) maxabs = fmax(maxabs, fabs(resv_state(r)[k]));
        CHECK(maxabs <= 1.0 && maxabs > 0, "%s state out of range: %g", names[i], maxabs);
        resv_destroy(r);
    }
}

static void test_determinism(void)
{
    printf("determinism\n");
    resv_config c;
    resv_config_default(&c);
    resv *a, *b;
    resv_create(&c, &a);
    resv_create(&c, &b);
    for (int t = 0; t < 100; t++) { double u = sin(t * 0.1); resv_step(a, &u); resv_step(b, &u); }
    CHECK(memcmp(resv_state(a), resv_state(b), c.size * sizeof(resv_real)) == 0, "same seed diverged");
    resv_destroy(a);
    resv_destroy(b);
}

static void test_mackey_glass(void)
{
    printf("mackey-glass prediction (tau=17)\n");
    enum { NTRAIN = 3000, NTEST = 1000, H = 84 };
    double *s = malloc((NTRAIN + NTEST + H) * sizeof *s);
    CHECK(resv_sig_mackey_glass(s, NTRAIN + NTEST + H, 17.0, 1.0) == 0, "generator");
    resv_sig_standardize(s, NTRAIN + NTEST + H, 1, NULL, NULL);

    resv_config c;
    resv_config_default(&c);
    c.size = 400;
    c.input_scaling = 0.5;

    double e1 = horizon_nrmse(&c, s, NTRAIN, NTEST, 1);
    printf("  ridge  N=%u  1-step  NRMSE=%.2e\n", c.size, e1);
    CHECK(e1 < 1e-2, "1-step NRMSE %.3g too high", e1);

    double e84 = horizon_nrmse(&c, s, NTRAIN, NTEST, H);
    printf("  ridge  N=%u  84-step NRMSE=%.2e\n", c.size, e84);
    CHECK(e84 < 0.2, "84-step NRMSE %.3g too high", e84);

    c.readout = RESV_READOUT_RLS;
    c.size = 100;
    double er = horizon_nrmse(&c, s, NTRAIN, NTEST, 1);
    printf("  rls    N=%u  1-step  NRMSE=%.2e\n", c.size, er);
    CHECK(er < 5e-2, "RLS 1-step NRMSE %.3g too high", er);
    free(s);
}

static void test_lorenz(void)
{
    printf("lorenz prediction (x,y,z -> x,y,z one step ahead)\n");
    enum { NTRAIN = 4000, NTEST = 1000 };
    size_t n = NTRAIN + NTEST + 1;
    double *s = malloc(3 * n * sizeof *s);
    CHECK(resv_sig_lorenz(s, n, 0.02) == 0, "generator");
    for (int d = 0; d < 3; d++) resv_sig_standardize(s + d, n, 3, NULL, NULL);

    resv_config c;
    resv_config_default(&c);
    c.n_inputs = 3;
    c.n_outputs = 3;
    c.size = 300;
    c.input_scaling = 0.3;
    c.leak_rate = 0.5;
    resv *r;
    resv_create(&c, &r);
    resv_train_begin(r);
    for (size_t t = 0; t < NTRAIN; t++) resv_train_add(r, &s[3 * t], &s[3 * (t + 1)]);
    CHECK(resv_train_finish(r) == RESV_OK, "train");

    double *pred = malloc(3 * NTEST * sizeof *pred);
    for (size_t t = 0; t < NTEST; t++) resv_run(r, &s[3 * (NTRAIN + t)], &pred[3 * t]);
    for (int d = 0; d < 3; d++) {
        double e = resv_nrmse(pred + d, &s[3 * (NTRAIN + 1) + d], NTEST, 3);
        printf("  %c NRMSE=%.2e\n", "xyz"[d], e);
        CHECK(e < 5e-2, "lorenz %c NRMSE %.3g", "xyz"[d], e);
    }
    free(pred);
    free(s);
    resv_destroy(r);
}

static void test_multiscale_and_readout(void)
{
    printf("multi-timescale leak, train stride, readout save/load\n");
    enum { NTRAIN = 3000, NTEST = 500 };
    double *s = malloc((NTRAIN + NTEST + 1) * sizeof *s);
    resv_sig_mackey_glass(s, NTRAIN + NTEST + 1, 17.0, 1.0);
    resv_sig_standardize(s, NTRAIN + NTEST + 1, 1, NULL, NULL);
    resv_config c;
    resv_config_default(&c);
    c.leak_min = 0.01;
    c.leak_rate = 0.5;
    c.train_stride = 3;
    double e = horizon_nrmse(&c, s, NTRAIN, NTEST, 1);
    printf("  leak 0.01..0.5, stride 3: 1-step NRMSE=%.2e\n", e);
    CHECK(e < 2e-2, "multiscale NRMSE %.3g", e);

    /* a model is (config, readout): a fresh instance with the readout predicts identically */
    resv *a, *b;
    resv_create(&c, &a);
    resv_create(&c, &b);
    resv_train_begin(a);
    for (int t = 0; t < NTRAIN; t++) resv_train_add(a, &s[t], &s[t + 1]);
    resv_train_finish(a);
    double *w = malloc(resv_readout_len(a) * sizeof *w);
    CHECK(resv_get_readout(a, w) == RESV_OK, "get readout");
    CHECK(resv_set_readout(b, w) == RESV_OK, "set readout");
    resv_reset_state(a);
    double ya = 0, yb = 0, maxd = 0;
    for (int t = 0; t < 200; t++) { resv_run(a, &s[t], &ya); resv_run(b, &s[t], &yb); maxd = fmax(maxd, fabs(ya - yb)); }
    CHECK(maxd == 0, "restored model differs by %g", maxd);
    free(w); free(s);
    resv_destroy(a); resv_destroy(b);
}

int main(void)
{
    test_config();
    test_topologies();
    test_determinism();
    test_mackey_glass();
    test_lorenz();
    test_multiscale_and_readout();
    printf(failures ? "\n%d FAILED\n" : "\nall tests passed\n", failures);
    return failures ? 1 : 0;
}
