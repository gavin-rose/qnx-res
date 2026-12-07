/* In-process backend: same API, engine hosted in the calling process. */
#include "resv_client.h"
#include "instance.h"

#include <stdlib.h>
#include <unistd.h>

struct resvc { int unused; };

int resvc_open(resvc **out)
{
    *out = calloc(1, sizeof **out);
    return *out ? 0 : RESV_ENOMEM;
}

void resvc_close(resvc *c) { free(c); }
const char *resvc_backend(const resvc *c) { (void)c; return "local"; }

#define WITH(id, expr) do { inst *i_ = reg_get(id); if (!i_) return RESV_ENOENT; \
    int r_ = (expr); reg_put(i_); return r_; } while (0)

int resvc_create(resvc *c, const resv_config *cfg, const char *name, int32_t *id)
{
    (void)c;
    inst *i;
    int st = reg_create(cfg, name, (int32_t)getpid(), 0, &i);
    if (!st) *id = i->id;
    return st;
}

int resvc_destroy(resvc *c, int32_t id) { (void)c; return reg_remove(id); }
int resvc_reset(resvc *c, int32_t id) { (void)c; WITH(id, inst_reset(i_)); }
int resvc_train_begin(resvc *c, int32_t id) { (void)c; WITH(id, inst_train_begin(i_)); }
int resvc_train(resvc *c, int32_t id, size_t n, const double *u, const double *y)
{ (void)c; WITH(id, inst_train(i_, n, u, y)); }
int resvc_train_finish(resvc *c, int32_t id, double *ms) { (void)c; WITH(id, inst_train_finish(i_, ms)); }
int resvc_run(resvc *c, int32_t id, size_t n, const double *u, const double *truth, double *y, uint32_t flags)
{ (void)c; WITH(id, inst_run(i_, n, u, truth, y, flags)); }
int resvc_report(resvc *c, int32_t id, const char *key, double value) { (void)c; WITH(id, inst_report(i_, key, value)); }
int resvc_status(resvc *c, int32_t id, const char *text) { (void)c; WITH(id, inst_set_status(i_, text)); }
int resvc_stats(resvc *c, int32_t id, resv_stats *out) { (void)c; WITH(id, (inst_stats(i_, out), 0)); }

int resvc_list(resvc *c, int32_t *ids, size_t max, size_t *n)
{
    (void)c;
    *n = reg_list(ids, max);
    return 0;
}

int resvc_personal(resvc *c, int32_t id, uint32_t op, double value, double *out)
{ (void)c; WITH(id, inst_personal(i_, op, value, 0, out)); }
int resvc_personal2(resvc *c, int32_t id, uint32_t op, double value, double value2, double *out)
{ (void)c; WITH(id, inst_personal(i_, op, value, value2, out)); }
int resvc_inbox(resvc *c, int32_t id, char *text, int *got)
{ (void)c; inst *i_ = reg_get(id); if (!i_) return RESV_ENOENT; *got = inst_inbox_take(i_, text); reg_put(i_); return 0; }

int resvc_outstats(resvc *c, int32_t id, double *n, double *mu, double *S)
{ (void)c; WITH(id, inst_outstats(i_, n, mu, S)); }

int resvc_train_last(resvc *c, int32_t id, size_t n, const double *u, const double *y)
{ (void)c; WITH(id, inst_train_last(i_, n, u, y)); }

static void local_store(void)
{ inst_store_dir = getenv("RESV_STORE") ? getenv("RESV_STORE") : "image/models"; }

int resvc_save(resvc *c, int32_t id, const char *name)
{ (void)c; local_store(); WITH(id, inst_save(i_, name)); }
int resvc_load(resvc *c, int32_t id, const char *name)
{ (void)c; local_store(); WITH(id, inst_load(i_, name)); }
