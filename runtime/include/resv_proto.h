/*
 * resvd wire protocol (QNX native message passing).
 *
 * Clients connect with name_open(RESV_SERVICE_NAME) and MsgSend a request that
 * starts with resv_req_hdr; the reply starts with resv_rep_hdr. Payload arrays
 * are raw doubles. The wire carries C structs as-is, so client and server must
 * share an architecture (true for local IPC). See docs/protocol.md.
 */
#ifndef RESV_PROTO_H
#define RESV_PROTO_H

#include <stdint.h>
#include "resv.h"

#define RESV_SERVICE_NAME   "resv"
#define RESV_PROTO_VERSION  1

/* Per-message payload cap; the client library splits larger batches. */
#define RESV_MAX_MSG        (128 * 1024)

/* Message types sit above the QNX I/O message range (_IO_MAX = 0x1ff). */
enum {
    RESV_MSG_HELLO = 0x1400,  /* -> resv_rep_hello */
    RESV_MSG_CREATE,          /* resv_req_create -> rep.instance */
    RESV_MSG_DESTROY,
    RESV_MSG_RESET,           /* zero state and running error statistics */
    RESV_MSG_TRAIN_BEGIN,
    RESV_MSG_TRAIN,           /* count rows: u[count*nin], y[count*nout]; with RESV_TRAIN_LAST: y[nout] for the last row only */
    RESV_MSG_TRAIN_FINISH,    /* -> rep.value = solve time in ms */
    RESV_MSG_RUN,             /* count rows: u[count*nin] (+ truth[count*nout]) -> y[count*nout] */
    RESV_MSG_REPORT,          /* resv_req_report: client-defined metric or status text */
    RESV_MSG_STATS,           /* -> resv_stats */
    RESV_MSG_LIST,            /* -> rep.count ids (int32) */
    RESV_MSG_PERSONAL,        /* resv_req_value, hdr.flags = RESV_PERS_* -> rep.value */
    RESV_MSG_INBOX,           /* -> rep.count 0 or 1, payload: one queued command text (RESV_INBOX_LEN) */
    RESV_MSG_SAVE,            /* resv_req_name: write readout, baseline and training statistics to the model store */
    RESV_MSG_LOAD,            /* resv_req_name: restore them into an instance with the same configuration */
    RESV_MSG_OUTSTATS         /* -> rep.count = nout, payload n[nout], mu[nout*nout], S[nout*nout] (see inst_outstats) */
};

/* Commands posted to an instance from the dashboard (POST /api/inbox) and polled by its client. */
#define RESV_INBOX_LEN   96
#define RESV_INBOX_SLOTS 32

/* PERSONAL operations (on-device personalization of the readout).
 * The baseline is the readout as last trained (or as last saved with BASELINE).
 * While learning is on, every RUN sample that carries truth adds its readout
 * features and its residual against the BASELINE prediction to an accumulator.
 * REFIT solves min |y - Zw|^2 + lam |w - w_base|^2 with lam = value x the mean
 * squared feature norm of the accumulated samples (value = prior strength in
 * "equivalent samples"), and installs it; rep.value = solve time in ms.
 * REVERT reinstalls the baseline. The accumulator survives REFIT and REVERT. */
#define RESV_PERS_LEARN_ON   1   /* value > 0: weight of each sample collected from now on (default 1) */
#define RESV_PERS_LEARN_OFF  2
#define RESV_PERS_REFIT      3
#define RESV_PERS_REVERT     4
#define RESV_PERS_BASELINE   5   /* current readout becomes the baseline */
#define RESV_PERS_CLEAR      6   /* drop accumulated samples */
#define RESV_PERS_KEEP_BASE  7   /* before training: also keep the training Gram (sum z z^T, sum z y) */
#define RESV_PERS_POOL       8   /* solve (G_train + value * G_cal + value2 * tr(G_train)/F * I) w = g_train + value * g_cal
                                  * and install it; value = per-sample weight of the collected samples (0: training only),
                                  * value2 = ridge relative to the mean diagonal of G_train. rep.value = solve ms */

/* TRAIN flags */
#define RESV_TRAIN_LAST     0x1   /* step through all rows, learn only the last (sequence-to-one) */

/* RUN flags */
#define RESV_RUN_TRUTH      0x1   /* truth rows follow the inputs */
#define RESV_RUN_FREE       0x2   /* inputs are fed-back predictions (closed loop) */
#define RESV_RUN_EVENT      0x4   /* live-view marker: a ground-truth event is active */
#define RESV_RUN_ALERT      0x8   /* live-view marker: the client's detector is alerting */

typedef struct {
    uint16_t type;
    uint16_t version;
    int32_t  instance;
    uint32_t count;
    uint32_t flags;
} resv_req_hdr;

typedef struct {
    int32_t  status;          /* resv_status, or RESV_EPROTO etc. below */
    int32_t  instance;
    uint32_t count;
    uint32_t reserved;
    double   value;
} resv_rep_hdr;

/* Additional status codes used over the wire (beyond resv_status). */
#define RESV_ENOENT   100     /* no such instance */
#define RESV_EFULL    101     /* instance table full */
#define RESV_EPROTO   102     /* malformed request */
#define RESV_EIO      103     /* transport failure (client side) */

#define RESV_NAME_LEN   32
#define RESV_TEXT_LEN   64
#define RESV_KEY_LEN    24
#define RESV_MAX_METRICS 32
#define RESV_LAT_WINDOW  1024

typedef struct {
    resv_req_hdr hdr;
    resv_config  config;
    char         name[RESV_NAME_LEN];
} resv_req_create;

typedef struct {
    resv_req_hdr hdr;
    char   key[RESV_KEY_LEN];   /* empty key: set status text instead */
    double value;
    char   text[RESV_TEXT_LEN];
} resv_req_report;

typedef struct {
    resv_req_hdr hdr;
    double value;
    double value2;
} resv_req_value;

/* model store entry name: [A-Za-z0-9_-], stored as <store dir>/<name>.model */
typedef struct {
    resv_req_hdr hdr;
    char name[RESV_NAME_LEN];
} resv_req_name;

typedef struct {
    uint32_t proto_version;
    uint32_t max_instances;
    uint32_t max_msg;
    uint32_t reserved;
} resv_rep_hello;

typedef struct {
    char   key[RESV_KEY_LEN];
    double value;
} resv_metric;

typedef struct {
    int32_t  id;
    int32_t  attached;          /* owning client still connected */
    int32_t  owner_pid;
    int32_t  trained;
    char     name[RESV_NAME_LEN];
    char     status[RESV_TEXT_LEN];
    resv_config config;

    uint32_t nnz;
    uint32_t n_metrics;
    uint64_t memory_bytes;
    uint64_t steps;
    uint64_t train_samples;
    uint64_t run_samples;

    double   train_ms;          /* last ridge solve */
    double   cpu_ms;            /* engine thread CPU time, all operations */
    double   lat_min_us, lat_mean_us, lat_max_us; /* per sample, engine only, since reset */
    double   lat_p50_us, lat_p99_us;             /* per sample, over the last RESV_LAT_WINDOW RUN calls */
    double   throughput_sps;    /* run samples per second of engine time */
    double   rmse, nrmse;       /* over RUN samples that carried truth, since reset */
    int32_t  learning;          /* personal accumulator collecting */
    int32_t  readout_mode;      /* 0 baseline, 1 personal, -1 untrained */
    uint64_t personal_n;        /* samples in the accumulator */
    double   personal_rho;      /* prior strength of the installed personal readout */
    double   refit_ms;          /* last refit solve */
    uint64_t personal_bytes;    /* accumulator memory */
    resv_metric metrics[RESV_MAX_METRICS];
} resv_stats;

#endif
