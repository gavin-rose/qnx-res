/* Hosted reservoir instances: engine + statistics + live-view buffers, and a
 * small registry. Shared by resvd and the in-process client backend. */
#ifndef RESV_INSTANCE_H
#define RESV_INSTANCE_H

#include <pthread.h>
#include <stdint.h>
#include "resv.h"
#include "resv_proto.h"

#define INST_MAX        16
#define VIZ_RING        1024
#define VIZ_DIMS        4
#define STATE_SNAP      128

typedef struct {
    float   u[VIZ_DIMS];
    float   y[VIZ_DIMS];
    float   t[VIZ_DIMS];
    uint8_t has_truth;
    uint8_t mark;               /* bit 0 free-run, bit 1 event, bit 2 alert (RUN flags >> 1) */
} viz_sample;

typedef struct inst {
    int32_t id;
    char    name[RESV_NAME_LEN];
    int32_t owner_pid;
    int32_t owner_conn;         /* transport connection id (scoid on QNX) */
    int     attached;

    resv           *r;
    pthread_mutex_t eng;        /* serialises engine operations */
    pthread_mutex_t st;         /* guards everything below */

    char     status[RESV_TEXT_LEN];
    uint64_t run_samples;
    double   train_ms;
    double   cpu_ns;
    double   run_ns;            /* engine wall time spent in RUN */
    float    lat_win[RESV_LAT_WINDOW];  /* per-sample ns of recent RUN calls */
    uint64_t lat_calls;
    double   lat_min_ns, lat_max_ns;
    double   se_sum, t_sum, t_sq;
    uint64_t truth_n;
    resv_metric metrics[RESV_MAX_METRICS];
    uint32_t n_metrics;

    viz_sample ring[VIZ_RING];
    uint64_t   seq;             /* samples ever written to ring */
    float      state[STATE_SNAP];
    uint32_t   state_n;

    /* on-device personalization (guarded by eng) */
    double  *base_w;            /* baseline readout, nout x F */
    double  *pG, *pg;           /* accumulator: sum z z^T (lower), sum z (t - z.w_base) */
    double   pz2;               /* sum |z|^2 */
    double   p_wt;              /* weight of each sample collected from now on (LEARN_ON value; 1 by default) */
    double   pool_w;            /* collected-sample weight of the last POOL solve */
    uint64_t pn;
    int      learning, personal, has_base;
    double   p_rho, refit_ms;
    double  *bG, *bg;           /* training Gram (lower) and sum z y, kept when keep_base */
    uint64_t bn;
    int      keep_base;

    char     inbox[RESV_INBOX_SLOTS][RESV_INBOX_LEN];   /* guarded by st */
    uint32_t inbox_head, inbox_n;

    /* registry bookkeeping (guarded by the registry lock) */
    int refs;
    int dead;
} inst;

/* registry */
int   reg_create(const resv_config *cfg, const char *name, int32_t pid, int32_t conn, inst **out);
inst *reg_get(int32_t id);              /* takes a reference, or NULL */
void  reg_put(inst *i);                 /* drops a reference; frees when removed and unreferenced */
int   reg_remove(int32_t id);
void  reg_detach_conn(int32_t conn);    /* owner went away: mark its instances detached */
size_t reg_list(int32_t *ids, size_t max);

/* operations (take the needed locks themselves) */
int inst_reset(inst *i);
int inst_train_begin(inst *i);
int inst_train(inst *i, size_t n, const double *u, const double *y);
int inst_train_last(inst *i, size_t n, const double *u, const double *y);
int inst_train_finish(inst *i, double *ms);
int inst_run(inst *i, size_t n, const double *u, const double *truth, double *y, uint32_t flags);
int inst_report(inst *i, const char *key, double value);
int inst_set_status(inst *i, const char *text);
void inst_stats(inst *i, resv_stats *out);
int inst_personal(inst *i, uint32_t op, double value, double value2, double *out);
/* output statistics of the pooled readout problem (one-hot targets): per-class weight n[nout], class means of the
 * outputs mu[nout][nout] and the pooled within-class output covariance S[nout][nout], for the installed readout */
int inst_outstats(inst *i, double *n, double *mu, double *S);
int inst_inbox_post(inst *i, const char *text);
/* model store (readout, baseline, training statistics); dir from resvd -s, name [A-Za-z0-9_-] */
extern const char *inst_store_dir;
int inst_save(inst *i, const char *name);
int inst_load(inst *i, const char *name);
int inst_inbox_take(inst *i, char *out);    /* 1 if a command was taken */

double now_ns(void);

#endif
