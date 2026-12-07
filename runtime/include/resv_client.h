/*
 * resv client API. Applications use this and nothing else; they do not see how
 * or where the reservoir runs.
 *
 * Two backends share this header:
 *   - QNX:  requests go to resvd over native message passing (client_qnx.c)
 *   - host: the engine runs in-process (client_local.c), for development
 *
 * All calls return 0 on success or a resv_status / RESV_E* code.
 */
#ifndef RESV_CLIENT_H
#define RESV_CLIENT_H

#include <stddef.h>
#include <stdint.h>
#include "resv.h"
#include "resv_proto.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct resvc resvc;

int  resvc_open(resvc **out);
void resvc_close(resvc *c);
const char *resvc_backend(const resvc *c);   /* "resvd" or "local" */
const char *resvc_strerror(int code);

int resvc_create(resvc *c, const resv_config *cfg, const char *name, int32_t *id);
int resvc_destroy(resvc *c, int32_t id);
int resvc_reset(resvc *c, int32_t id);

int resvc_train_begin(resvc *c, int32_t id);
/* n rows of u[n*nin] and y[n*nout]; split into messages as needed */
int resvc_train(resvc *c, int32_t id, size_t n, const double *u, const double *y);
int resvc_train_finish(resvc *c, int32_t id, double *solve_ms);
/* sequence-to-one: step through n rows of u, learn one target row y[nout] at the last
 * row (one message, so n*nin + nout doubles must fit RESV_MAX_MSG) */
int resvc_train_last(resvc *c, int32_t id, size_t n, const double *u, const double *y);

/* n rows in, n rows of y out. truth (n*nout) is optional and feeds the
 * runtime's error statistics and live view. flags: RESV_RUN_* */
int resvc_run(resvc *c, int32_t id, size_t n, const double *u, const double *truth,
              double *y, uint32_t flags);

int resvc_report(resvc *c, int32_t id, const char *key, double value);
int resvc_status(resvc *c, int32_t id, const char *text);
int resvc_stats(resvc *c, int32_t id, resv_stats *out);
int resvc_list(resvc *c, int32_t *ids, size_t max, size_t *n);

/* On-device personalization; op = RESV_PERS_*, value = prior strength for REFIT
 * (0: default 10). *out (optional) receives the refit solve time in ms. */
int resvc_personal(resvc *c, int32_t id, uint32_t op, double value, double *out);
/* RESV_PERS_POOL: value = per-sample weight of the collected samples, value2 = relative ridge */
int resvc_personal2(resvc *c, int32_t id, uint32_t op, double value, double value2, double *out);
/* next command posted from the dashboard; *got = 0 if none. text holds RESV_INBOX_LEN bytes */
int resvc_inbox(resvc *c, int32_t id, char *text, int *got);
/* model store: save / restore readout, baseline and training statistics under a name ([A-Za-z0-9_-]) */
int resvc_save(resvc *c, int32_t id, const char *name);
int resvc_load(resvc *c, int32_t id, const char *name);
/* output statistics of the installed pooled readout (one-hot targets): per-class weight n[nout], class output
 * means mu[nout*nout] (row = class) and pooled within-class output covariance S[nout*nout] */
int resvc_outstats(resvc *c, int32_t id, double *n, double *mu, double *S);

#ifdef __cplusplus
}
#endif
#endif
