/*
 * resvd: QNX service hosting reservoir instances.
 *
 * Clients talk to it with native message passing (see resv_proto.h and
 * docs/protocol.md); a pool of threads receives on one named channel, and
 * because QNX message passing propagates client priority, a high-priority
 * client is served at its own priority. An embedded HTTP server (http.c)
 * publishes live state for the dashboard.
 */
#include "instance.h"
#include "resv_proto.h"
#include "http.h"

#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/dispatch.h>
#include <sys/iomsg.h>
#include <sys/neutrino.h>

#define RECV_BUF (RESV_MAX_MSG + 4096)

static name_attach_t *att;
static uint32_t max_size = 2000;

static void reply(int rcvid, int status, int32_t id, uint32_t count, double value,
                  const void *payload, size_t len)
{
    resv_rep_hdr rep = { .status = status, .instance = id, .count = count, .value = value };
    iov_t iov[2];
    SETIOV(&iov[0], &rep, sizeof rep);
    SETIOV(&iov[1], (void *)payload, len);
    MsgReplyv(rcvid, EOK, iov, len ? 2 : 1);
}

static void handle(int rcvid, const struct _msg_info *info, char *buf, double *out)
{
    const resv_req_hdr *h = (const resv_req_hdr *)buf;
    const size_t got = info->msglen;

    if (got < sizeof *h || h->version != RESV_PROTO_VERSION) {
        reply(rcvid, RESV_EPROTO, 0, 0, 0, NULL, 0);
        return;
    }

    if (h->type == RESV_MSG_HELLO) {
        resv_rep_hello hello = { RESV_PROTO_VERSION, INST_MAX, RESV_MAX_MSG, 0 };
        reply(rcvid, RESV_OK, 0, 0, 0, &hello, sizeof hello);
        return;
    }
    if (h->type == RESV_MSG_CREATE) {
        const resv_req_create *m = (const resv_req_create *)buf;
        if (got < sizeof *m) { reply(rcvid, RESV_EPROTO, 0, 0, 0, NULL, 0); return; }
        if (m->config.size > max_size || m->config.n_inputs > 64 || m->config.n_outputs > 64) {
            reply(rcvid, RESV_EINVAL, 0, 0, 0, NULL, 0);
            return;
        }
        char name[RESV_NAME_LEN];
        memcpy(name, m->name, sizeof name);
        name[sizeof name - 1] = 0;
        inst *i;
        int st = reg_create(&m->config, name, info->pid, info->scoid, &i);
        reply(rcvid, st, st ? 0 : i->id, 0, 0, NULL, 0);
        return;
    }
    if (h->type == RESV_MSG_LIST) {
        int32_t ids[INST_MAX];
        size_t n = reg_list(ids, INST_MAX);
        reply(rcvid, RESV_OK, 0, (uint32_t)n, 0, ids, n * sizeof *ids);
        return;
    }
    if (h->type == RESV_MSG_DESTROY) {
        reply(rcvid, reg_remove(h->instance), h->instance, 0, 0, NULL, 0);
        return;
    }

    inst *i = reg_get(h->instance);
    if (!i) { reply(rcvid, RESV_ENOENT, h->instance, 0, 0, NULL, 0); return; }
    const resv_config *c = resv_get_config(i->r);
    const size_t nin = c->n_inputs, nout = c->n_outputs;
    const double *payload = (const double *)(buf + sizeof *h);

    switch (h->type) {
    case RESV_MSG_RESET:
        reply(rcvid, inst_reset(i), i->id, 0, 0, NULL, 0);
        break;
    case RESV_MSG_TRAIN_BEGIN:
        reply(rcvid, inst_train_begin(i), i->id, 0, 0, NULL, 0);
        break;
    case RESV_MSG_TRAIN: {
        int last = (h->flags & RESV_TRAIN_LAST) != 0;
        size_t need = sizeof *h + ((size_t)h->count * nin + (last ? nout : (size_t)h->count * nout)) * sizeof(double);
        if (got < need) { reply(rcvid, RESV_EPROTO, i->id, 0, 0, NULL, 0); break; }
        int st = last ? inst_train_last(i, h->count, payload, payload + (size_t)h->count * nin)
                      : inst_train(i, h->count, payload, payload + (size_t)h->count * nin);
        reply(rcvid, st, i->id, h->count, 0, NULL, 0);
        break;
    }
    case RESV_MSG_TRAIN_FINISH: {
        double ms = 0;
        int st = inst_train_finish(i, &ms);
        reply(rcvid, st, i->id, 0, ms, NULL, 0);
        break;
    }
    case RESV_MSG_RUN: {
        int has_truth = (h->flags & RESV_RUN_TRUTH) != 0;
        size_t need = sizeof *h + (size_t)h->count * (nin + (has_truth ? nout : 0)) * sizeof(double);
        if (got < need || (size_t)h->count * nout * sizeof(double) > RESV_MAX_MSG) {
            reply(rcvid, RESV_EPROTO, i->id, 0, 0, NULL, 0);
            break;
        }
        const double *truth = has_truth ? payload + (size_t)h->count * nin : NULL;
        int st = inst_run(i, h->count, payload, truth, out, h->flags);
        /* the priority this receive thread ran the step at: QNX lends the sender's priority to the
           receiving thread, so a real-time client is served at its own priority */
        int policy;
        struct sched_param sp;
        if (pthread_getschedparam(pthread_self(), &policy, &sp) == 0) inst_report(i, "srv_prio", sp.sched_priority);
        inst_report(i, "cli_prio", info->priority);
        reply(rcvid, st, i->id, h->count, 0, out, st ? 0 : (size_t)h->count * nout * sizeof(double));
        break;
    }
    case RESV_MSG_REPORT: {
        const resv_req_report *m = (const resv_req_report *)buf;
        if (got < sizeof *m) { reply(rcvid, RESV_EPROTO, i->id, 0, 0, NULL, 0); break; }
        char key[RESV_KEY_LEN], text[RESV_TEXT_LEN];
        memcpy(key, m->key, sizeof key); key[sizeof key - 1] = 0;
        memcpy(text, m->text, sizeof text); text[sizeof text - 1] = 0;
        int st = key[0] ? inst_report(i, key, m->value) : inst_set_status(i, text);
        reply(rcvid, st, i->id, 0, 0, NULL, 0);
        break;
    }
    case RESV_MSG_PERSONAL: {
        const resv_req_value *m = (const resv_req_value *)buf;
        if (got < sizeof *m) { reply(rcvid, RESV_EPROTO, i->id, 0, 0, NULL, 0); break; }
        double v = 0;
        int st = inst_personal(i, h->flags, m->value, m->value2, &v);
        reply(rcvid, st, i->id, 0, v, NULL, 0);
        break;
    }
    case RESV_MSG_SAVE:
    case RESV_MSG_LOAD: {
        const resv_req_name *m = (const resv_req_name *)buf;
        if (got < sizeof *m) { reply(rcvid, RESV_EPROTO, i->id, 0, 0, NULL, 0); break; }
        char name[RESV_NAME_LEN];
        memcpy(name, m->name, sizeof name);
        name[sizeof name - 1] = 0;
        int st = h->type == RESV_MSG_SAVE ? inst_save(i, name) : inst_load(i, name);
        if (!st) inst_set_status(i, h->type == RESV_MSG_SAVE ? "model saved" : "model loaded");
        reply(rcvid, st, i->id, 0, 0, NULL, 0);
        break;
    }
    case RESV_MSG_OUTSTATS: {
        size_t len = (size_t)nout * (1 + 2 * nout) * sizeof(double);
        if (len > RESV_MAX_MSG) { reply(rcvid, RESV_EPROTO, i->id, 0, 0, NULL, 0); break; }
        int st = inst_outstats(i, out, out + nout, out + nout + (size_t)nout * nout);
        reply(rcvid, st, i->id, nout, 0, out, st ? 0 : len);
        break;
    }
    case RESV_MSG_INBOX: {
        char text[RESV_INBOX_LEN];
        int got = inst_inbox_take(i, text);
        reply(rcvid, RESV_OK, i->id, (uint32_t)got, 0, got ? text : NULL, got ? sizeof text : 0);
        break;
    }
    case RESV_MSG_STATS: {
        resv_stats s;
        inst_stats(i, &s);
        reply(rcvid, RESV_OK, i->id, 0, 0, &s, sizeof s);
        break;
    }
    default:
        reply(rcvid, RESV_EPROTO, i->id, 0, 0, NULL, 0);
    }
    reg_put(i);
}

static void *worker(void *arg)
{
    (void)arg;
    char *buf = malloc(RECV_BUF);
    double *out = malloc(RESV_MAX_MSG);
    if (!buf || !out) { perror("resvd: worker alloc"); exit(1); }

    for (;;) {
        struct _msg_info info;
        int rcvid = MsgReceive(att->chid, buf, RECV_BUF, &info);
        if (rcvid == -1) {
            if (errno == EINTR) continue;
            perror("resvd: MsgReceive");
            break;
        }
        if (rcvid == 0) {
            struct _pulse *p = (struct _pulse *)buf;
            if (p->code == _PULSE_CODE_DISCONNECT) {
                reg_detach_conn(p->scoid);
                ConnectDetach(p->scoid);
            }
            continue;
        }
        uint16_t type = *(uint16_t *)buf;
        if (type == _IO_CONNECT) { MsgReply(rcvid, EOK, NULL, 0); continue; }
        if (type > _IO_BASE && type <= _IO_MAX) { MsgError(rcvid, ENOSYS); continue; }
        if (info.srcmsglen > RECV_BUF) { MsgError(rcvid, EMSGSIZE); continue; }
        handle(rcvid, &info, buf, out);
    }
    free(buf);
    free(out);
    return NULL;
}

static void usage(const char *argv0)
{
    fprintf(stderr,
        "usage: %s [-t threads] [-p http_port] [-w webdir] [-b bindir] [-m max_size] [-s model_store_dir]\n"
        "  -t  receive threads (default 4)\n"
        "  -p  dashboard port, 0 to disable (default 8080)\n"
        "  -w  dashboard static files (default /data/resv/web)\n"
        "  -b  directory holding resv-demo/resv-bench for launch requests (default /data/resv/bin)\n"
        "  -m  largest reservoir a client may create (default 2000)\n", argv0);
}

int main(int argc, char **argv)
{
    int threads = 4, port = 8080, opt;
    const char *webdir = "/data/resv/web", *bindir = "/data/resv/bin";
    while ((opt = getopt(argc, argv, "t:p:w:b:m:s:h")) != -1) {
        switch (opt) {
        case 't': threads = atoi(optarg); break;
        case 'p': port = atoi(optarg); break;
        case 'w': webdir = optarg; break;
        case 's': inst_store_dir = optarg; break;
        case 'b': bindir = optarg; break;
        case 'm': max_size = (uint32_t)strtoul(optarg, NULL, 10); break;
        default: usage(argv[0]); return opt == 'h' ? 0 : 2;
        }
    }
    if (threads < 1) threads = 1;
    signal(SIGPIPE, SIG_IGN);
    signal(SIGCHLD, SIG_IGN);   /* launched demos are reaped automatically */

    att = name_attach(NULL, RESV_SERVICE_NAME, 0);
    if (!att) { perror("resvd: name_attach"); return 1; }

    if (port > 0 && http_start(port, webdir, bindir) != 0)
        fprintf(stderr, "resvd: dashboard disabled (port %d unavailable)\n", port);

    printf("resvd: serving '%s' with %d threads, dashboard on :%d\n", RESV_SERVICE_NAME, threads, port);
    fflush(stdout);

    pthread_t tid;
    for (int k = 1; k < threads; k++) pthread_create(&tid, NULL, worker, NULL);
    worker(NULL);
    name_detach(att, 0);
    return 1;
}
