/* QNX backend: requests go to resvd over native message passing. */
#include "resv_client.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/dispatch.h>
#include <sys/neutrino.h>

struct resvc {
    int coid;
};

typedef struct { uint32_t nin, nout; int32_t id; } shape_t;

int resvc_open(resvc **out)
{
    resvc *c = calloc(1, sizeof *c);
    if (!c) return RESV_ENOMEM;
    c->coid = name_open(RESV_SERVICE_NAME, 0);
    if (c->coid == -1) { free(c); return RESV_EIO; }
    *out = c;
    return 0;
}

void resvc_close(resvc *c)
{
    if (!c) return;
    name_close(c->coid);
    free(c);
}

const char *resvc_backend(const resvc *c) { (void)c; return "resvd"; }

static void hdr_init(resv_req_hdr *h, uint16_t type, int32_t id, uint32_t count, uint32_t flags)
{
    h->type = type;
    h->version = RESV_PROTO_VERSION;
    h->instance = id;
    h->count = count;
    h->flags = flags;
}

/* Send siov parts, receive a reply header plus optional payload. */
static int xfer(resvc *c, iov_t *siov, int sparts, resv_rep_hdr *rep, void *rbuf, size_t rlen)
{
    iov_t riov[2];
    SETIOV(&riov[0], rep, sizeof *rep);
    SETIOV(&riov[1], rbuf, rlen);
    if (MsgSendv(c->coid, siov, sparts, riov, rlen ? 2 : 1) == -1) return RESV_EIO;
    return rep->status;
}

static int simple(resvc *c, uint16_t type, int32_t id, resv_rep_hdr *rep)
{
    resv_req_hdr h;
    resv_rep_hdr local;
    iov_t iov;
    hdr_init(&h, type, id, 0, 0);
    SETIOV(&iov, &h, sizeof h);
    return xfer(c, &iov, 1, rep ? rep : &local, NULL, 0);
}

static int get_shape(resvc *c, int32_t id, shape_t *s)
{
    resv_stats st;
    int r = resvc_stats(c, id, &st);
    if (r) return r;
    s->nin = st.config.n_inputs;
    s->nout = st.config.n_outputs;
    s->id = id;
    return 0;
}

int resvc_create(resvc *c, const resv_config *cfg, const char *name, int32_t *id)
{
    resv_req_create m;
    memset(&m, 0, sizeof m);
    hdr_init(&m.hdr, RESV_MSG_CREATE, 0, 0, 0);
    m.config = *cfg;
    if (name) strncpy(m.name, name, sizeof m.name - 1);
    iov_t iov;
    SETIOV(&iov, &m, sizeof m);
    resv_rep_hdr rep;
    int st = xfer(c, &iov, 1, &rep, NULL, 0);
    if (!st) *id = rep.instance;
    return st;
}

int resvc_destroy(resvc *c, int32_t id)     { return simple(c, RESV_MSG_DESTROY, id, NULL); }
int resvc_reset(resvc *c, int32_t id)       { return simple(c, RESV_MSG_RESET, id, NULL); }
int resvc_train_begin(resvc *c, int32_t id) { return simple(c, RESV_MSG_TRAIN_BEGIN, id, NULL); }

int resvc_train_finish(resvc *c, int32_t id, double *ms)
{
    resv_rep_hdr rep;
    int st = simple(c, RESV_MSG_TRAIN_FINISH, id, &rep);
    if (!st && ms) *ms = rep.value;
    return st;
}

int resvc_train(resvc *c, int32_t id, size_t n, const double *u, const double *y)
{
    shape_t s;
    int st = get_shape(c, id, &s);
    if (st) return st;
    size_t row = (s.nin + s.nout) * sizeof(double);
    size_t chunk = (RESV_MAX_MSG - sizeof(resv_req_hdr)) / row;
    for (size_t off = 0; off < n && !st; off += chunk) {
        size_t k = n - off < chunk ? n - off : chunk;
        resv_req_hdr h;
        hdr_init(&h, RESV_MSG_TRAIN, id, (uint32_t)k, 0);
        iov_t iov[3];
        SETIOV(&iov[0], &h, sizeof h);
        SETIOV(&iov[1], (void *)(u + off * s.nin), k * s.nin * sizeof(double));
        SETIOV(&iov[2], (void *)(y + off * s.nout), k * s.nout * sizeof(double));
        resv_rep_hdr rep;
        st = xfer(c, iov, 3, &rep, NULL, 0);
    }
    return st;
}

int resvc_run(resvc *c, int32_t id, size_t n, const double *u, const double *truth, double *y, uint32_t flags)
{
    shape_t s;
    int st;
    /* Shape lookup costs a round trip; cache the last instance for streaming loops. */
    static __thread shape_t cache = {0, 0, 0};
    if (cache.id == id && cache.nin) s = cache;
    else { if ((st = get_shape(c, id, &s))) return st; cache = s; }

    if (truth) flags |= RESV_RUN_TRUTH; else flags &= ~RESV_RUN_TRUTH;
    size_t row = (s.nin + (truth ? s.nout : 0)) * sizeof(double);
    size_t rrow = s.nout * sizeof(double);
    size_t big = row > rrow ? row : rrow;
    size_t chunk = (RESV_MAX_MSG - sizeof(resv_req_hdr)) / big;
    st = 0;
    for (size_t off = 0; off < n && !st; off += chunk) {
        size_t k = n - off < chunk ? n - off : chunk;
        resv_req_hdr h;
        hdr_init(&h, RESV_MSG_RUN, id, (uint32_t)k, flags);
        iov_t iov[3];
        int parts = 2;
        SETIOV(&iov[0], &h, sizeof h);
        SETIOV(&iov[1], (void *)(u + off * s.nin), k * s.nin * sizeof(double));
        if (truth) { SETIOV(&iov[2], (void *)(truth + off * s.nout), k * s.nout * sizeof(double)); parts = 3; }
        resv_rep_hdr rep;
        st = xfer(c, iov, parts, &rep, y + off * s.nout, k * s.nout * sizeof(double));
    }
    return st;
}

static int report(resvc *c, int32_t id, const char *key, double value, const char *text)
{
    resv_req_report m;
    memset(&m, 0, sizeof m);
    hdr_init(&m.hdr, RESV_MSG_REPORT, id, 0, 0);
    if (key) strncpy(m.key, key, sizeof m.key - 1);
    if (text) strncpy(m.text, text, sizeof m.text - 1);
    m.value = value;
    iov_t iov;
    SETIOV(&iov, &m, sizeof m);
    resv_rep_hdr rep;
    return xfer(c, &iov, 1, &rep, NULL, 0);
}

int resvc_report(resvc *c, int32_t id, const char *key, double value)
{
    if (!key || !*key) return RESV_EINVAL;
    return report(c, id, key, value, NULL);
}

int resvc_status(resvc *c, int32_t id, const char *text) { return report(c, id, NULL, 0, text); }

int resvc_stats(resvc *c, int32_t id, resv_stats *out)
{
    resv_req_hdr h;
    hdr_init(&h, RESV_MSG_STATS, id, 0, 0);
    iov_t iov;
    SETIOV(&iov, &h, sizeof h);
    resv_rep_hdr rep;
    return xfer(c, &iov, 1, &rep, out, sizeof *out);
}

int resvc_list(resvc *c, int32_t *ids, size_t max, size_t *n)
{
    resv_req_hdr h;
    hdr_init(&h, RESV_MSG_LIST, 0, 0, 0);
    iov_t iov;
    SETIOV(&iov, &h, sizeof h);
    resv_rep_hdr rep;
    int st = xfer(c, &iov, 1, &rep, ids, max * sizeof *ids);
    if (!st) *n = rep.count < max ? rep.count : max;
    return st;
}

int resvc_personal(resvc *c, int32_t id, uint32_t op, double value, double *out)
{
    return resvc_personal2(c, id, op, value, 0, out);
}

int resvc_inbox(resvc *c, int32_t id, char *text, int *got)
{
    resv_req_hdr h;
    hdr_init(&h, RESV_MSG_INBOX, id, 0, 0);
    iov_t iov;
    SETIOV(&iov, &h, sizeof h);
    resv_rep_hdr rep;
    int st = xfer(c, &iov, 1, &rep, text, RESV_INBOX_LEN);
    *got = !st && rep.count;
    return st;
}

int resvc_personal2(resvc *c, int32_t id, uint32_t op, double value, double value2, double *out)
{
    resv_req_value m;
    memset(&m, 0, sizeof m);
    hdr_init(&m.hdr, RESV_MSG_PERSONAL, id, 0, op);
    m.value = value;
    m.value2 = value2;
    iov_t iov;
    SETIOV(&iov, &m, sizeof m);
    resv_rep_hdr rep;
    int st = xfer(c, &iov, 1, &rep, NULL, 0);
    if (!st && out) *out = rep.value;
    return st;
}

int resvc_train_last(resvc *c, int32_t id, size_t n, const double *u, const double *y)
{
    shape_t s;
    int st = get_shape(c, id, &s);
    if (st) return st;
    if (sizeof(resv_req_hdr) + (n * s.nin + s.nout) * sizeof(double) > RESV_MAX_MSG) return RESV_EINVAL;
    resv_req_hdr h;
    hdr_init(&h, RESV_MSG_TRAIN, id, (uint32_t)n, RESV_TRAIN_LAST);
    iov_t iov[3];
    SETIOV(&iov[0], &h, sizeof h);
    SETIOV(&iov[1], (void *)u, n * s.nin * sizeof(double));
    SETIOV(&iov[2], (void *)y, s.nout * sizeof(double));
    resv_rep_hdr rep;
    return xfer(c, iov, 3, &rep, NULL, 0);
}

int resvc_outstats(resvc *c, int32_t id, double *n, double *mu, double *S)
{
    shape_t s;
    int st = get_shape(c, id, &s);
    if (st) return st;
    size_t nout = s.nout, len = nout * (1 + 2 * nout) * sizeof(double);
    double *buf = malloc(len);
    if (!buf) return RESV_ENOMEM;
    resv_req_hdr h;
    hdr_init(&h, RESV_MSG_OUTSTATS, id, 0, 0);
    iov_t iov;
    SETIOV(&iov, &h, sizeof h);
    resv_rep_hdr rep;
    st = xfer(c, &iov, 1, &rep, buf, len);
    if (!st) {
        memcpy(n, buf, nout * sizeof *n);
        memcpy(mu, buf + nout, nout * nout * sizeof *mu);
        memcpy(S, buf + nout + nout * nout, nout * nout * sizeof *S);
    }
    free(buf);
    return st;
}

static int named(resvc *c, uint16_t type, int32_t id, const char *name)
{
    resv_req_name m;
    memset(&m, 0, sizeof m);
    hdr_init(&m.hdr, type, id, 0, 0);
    strncpy(m.name, name, sizeof m.name - 1);
    iov_t iov;
    SETIOV(&iov, &m, sizeof m);
    resv_rep_hdr rep;
    return xfer(c, &iov, 1, &rep, NULL, 0);
}
int resvc_save(resvc *c, int32_t id, const char *name) { return named(c, RESV_MSG_SAVE, id, name); }
int resvc_load(resvc *c, int32_t id, const char *name) { return named(c, RESV_MSG_LOAD, id, name); }
