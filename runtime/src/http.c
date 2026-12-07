/*
 * Minimal HTTP/1.1 server for the Grip Lab page (POSIX sockets).
 *
 *   GET  /                      static files from webdir
 *   GET  /api/system            target information and resvd CPU use
 *   GET  /api/instances         statistics for every instance
 *   GET  /api/events            server-sent events, 10 Hz: stats + new samples + state
 *   POST /api/remove?id=N       remove a detached instance
 *   POST /api/inbox?id=N&cmd=TEXT  queue a command for the instance's client ([A-Za-z0-9_=,.:-] only)
 *   POST /api/personal?id=N&op=learn|nolearn|refit|revert|baseline|clear[&rho=R]
 *                               on-device personalization of an instance's readout
 *
 * It listens on all interfaces because QEMU user networking forwards from the
 * host; there is no authentication, so expose it only on a lab network.
 */
#include "http.h"
#include "instance.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>
#ifdef __QNXNTO__
#include <sys/neutrino.h>
#endif


static const char *g_webdir;
static double g_start_ns;


/* Dashboard threads run below client priority: the default thread priority is
 * 10, and demos stream at 10 (round-robin) or higher (SCHED_FIFO). */
#define HTTP_PRIO 8

/* ------------------------------------------------------- string builder -- */
typedef struct { char *p; size_t n, cap; } sb_t;

static void sb_grow(sb_t *s, size_t need)
{
    if (s->n + need + 1 <= s->cap) return;
    size_t cap = s->cap ? s->cap : 4096;
    while (cap < s->n + need + 1) cap *= 2;
    char *p = realloc(s->p, cap);
    if (!p) abort();
    s->p = p;
    s->cap = cap;
}

static void sb_printf(sb_t *s, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int k = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    sb_grow(s, (size_t)k);
    va_start(ap, fmt);
    vsnprintf(s->p + s->n, s->cap - s->n, fmt, ap);
    va_end(ap);
    s->n += (size_t)k;
}

static void sb_str(sb_t *s, const char *str)   /* JSON string literal */
{
    sb_printf(s, "\"");
    for (; *str; str++) {
        unsigned char ch = (unsigned char)*str;
        if (ch == '"' || ch == '\\') sb_printf(s, "\\%c", ch);
        else if (ch < 0x20) sb_printf(s, "\\u%04x", ch);
        else sb_printf(s, "%c", ch);
    }
    sb_printf(s, "\"");
}

static void sb_num(sb_t *s, double v)
{
    if (isfinite(v)) sb_printf(s, "%.6g", v);
    else sb_printf(s, "null");
}

/* ------------------------------------------------------------- system ---- */
static double proc_cpu_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static pthread_mutex_t cpu_lock = PTHREAD_MUTEX_INITIALIZER;
static double cpu_last_wall, cpu_last_proc, cpu_pct;

static double resvd_cpu_pct(void)
{
    pthread_mutex_lock(&cpu_lock);
    double w = now_ns(), p = proc_cpu_ns();
    if (cpu_last_wall > 0 && w - cpu_last_wall > 2e8) {
        cpu_pct = 100.0 * (p - cpu_last_proc) / (w - cpu_last_wall);
        cpu_last_wall = w;
        cpu_last_proc = p;
    } else if (cpu_last_wall == 0) {
        cpu_last_wall = w;
        cpu_last_proc = p;
    }
    double v = cpu_pct;
    pthread_mutex_unlock(&cpu_lock);
    return v;
}

static void json_system(sb_t *s)
{
    struct utsname u;
    uname(&u);
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    sb_printf(s, "{\"sysname\":");
    sb_str(s, u.sysname);
    sb_printf(s, ",\"release\":");
    sb_str(s, u.release);
    sb_printf(s, ",\"machine\":");
    sb_str(s, u.machine);
    sb_printf(s, ",\"hostname\":");
    sb_str(s, u.nodename);
    sb_printf(s, ",\"cpus\":%ld,\"uptime_s\":", cpus);
    sb_num(s, (now_ns() - g_start_ns) / 1e9);
    sb_printf(s, ",\"cpu_pct\":");
    sb_num(s, resvd_cpu_pct());
#ifdef __QNXNTO__
    struct _clockperiod cp;
    if (ClockPeriod(CLOCK_REALTIME, NULL, &cp, 0) == 0) { sb_printf(s, ",\"tick_us\":"); sb_num(s, cp.nsec / 1000.0); }
#endif
    sb_printf(s, "}");
}

/* ------------------------------------------------------------ instances -- */
static const char *topo_name[] = {"random", "ring", "small-world"};
static const char *act_name[] = {"tanh", "sigmoid", "linear"};
static const char *readout_name[] = {"ridge", "rls"};

static void json_stats(sb_t *s, const resv_stats *st)
{
    const resv_config *c = &st->config;
    sb_printf(s, "{\"id\":%d,\"name\":", st->id);
    sb_str(s, st->name);
    sb_printf(s, ",\"status\":");
    sb_str(s, st->status);
    sb_printf(s, ",\"attached\":%s,\"trained\":%s,\"pid\":%d",
              st->attached ? "true" : "false", st->trained ? "true" : "false", st->owner_pid);
    sb_printf(s, ",\"config\":{\"n_inputs\":%u,\"n_outputs\":%u,\"size\":%u,\"topology\":\"%s\","
                 "\"spectral_radius\":", c->n_inputs, c->n_outputs, c->size,
              topo_name[c->topology % 3]);
    sb_num(s, c->spectral_radius);
    sb_printf(s, ",\"sparsity\":"); sb_num(s, c->sparsity);
    sb_printf(s, ",\"leak_rate\":"); sb_num(s, c->leak_rate);
    sb_printf(s, ",\"input_scaling\":"); sb_num(s, c->input_scaling);
    sb_printf(s, ",\"activation\":\"%s\",\"readout\":\"%s\",\"ridge_lambda\":",
              act_name[c->activation % 3], readout_name[c->readout % 2]);
    sb_num(s, c->ridge_lambda);
    sb_printf(s, ",\"seed\":%llu}", (unsigned long long)c->seed);
    sb_printf(s, ",\"nnz\":%u,\"memory_bytes\":%llu,\"steps\":%llu,\"train_samples\":%llu,\"run_samples\":%llu",
              st->nnz, (unsigned long long)st->memory_bytes, (unsigned long long)st->steps,
              (unsigned long long)st->train_samples, (unsigned long long)st->run_samples);
    const struct { const char *k; double v; } nums[] = {
        {"train_ms", st->train_ms}, {"cpu_ms", st->cpu_ms},
        {"lat_min_us", st->lat_min_us}, {"lat_mean_us", st->lat_mean_us},
        {"lat_p50_us", st->lat_p50_us}, {"lat_p99_us", st->lat_p99_us},
        {"lat_max_us", st->lat_max_us}, {"throughput_sps", st->throughput_sps},
        {"rmse", st->rmse}, {"nrmse", st->nrmse},
        {"personal_rho", st->personal_rho}, {"refit_ms", st->refit_ms},
    };
    for (size_t k = 0; k < sizeof nums / sizeof nums[0]; k++) {
        sb_printf(s, ",\"%s\":", nums[k].k);
        sb_num(s, nums[k].v);
    }
    sb_printf(s, ",\"learning\":%d,\"readout_mode\":%d,\"personal_n\":%llu,\"personal_bytes\":%llu",
              st->learning, st->readout_mode, (unsigned long long)st->personal_n, (unsigned long long)st->personal_bytes);
    sb_printf(s, ",\"metrics\":{");
    for (uint32_t k = 0; k < st->n_metrics; k++) {
        if (k) sb_printf(s, ",");
        sb_str(s, st->metrics[k].key);
        sb_printf(s, ":");
        sb_num(s, st->metrics[k].value);
    }
    sb_printf(s, "}}");
}

typedef struct { int32_t id; uint64_t seq; } cursor_t;

/* Append an instance with live-view samples newer than *cur (and update it). */
static void json_instance_live(sb_t *s, inst *i, cursor_t *cur)
{
    resv_stats st;
    inst_stats(i, &st);
    json_stats(s, &st);
    s->n--;   /* reopen the object */

    pthread_mutex_lock(&i->st);
    uint64_t end = i->seq, from = cur->seq;
    if (end - from > VIZ_RING || from > end) from = end > VIZ_RING ? end - VIZ_RING : 0;
    sb_printf(s, ",\"seq\":%llu,\"samples\":[", (unsigned long long)from);
    for (uint64_t q = from; q < end; q++) {
        const viz_sample *v = &i->ring[q % VIZ_RING];
        /* [u0..u3, y0..y3, t0..t3, mark] */
        const float *groups[3] = {v->u, v->y, v->t};
        sb_printf(s, q == from ? "[" : ",[");
        for (int g = 0; g < 3; g++)
            for (int d = 0; d < VIZ_DIMS; d++) {
                float x = groups[g][d];
                if (g == 2 && !v->has_truth) sb_printf(s, "null,");
                else if (isfinite(x)) sb_printf(s, "%.4g,", x);
                else sb_printf(s, "null,");
            }
        sb_printf(s, "%d]", v->mark);
    }
    sb_printf(s, "],\"state\":[");
    for (uint32_t k = 0; k < i->state_n; k++) sb_printf(s, "%s%.3f", k ? "," : "", i->state[k]);
    sb_printf(s, "]}");
    pthread_mutex_unlock(&i->st);
    cur->seq = end;
}

static void json_instances(sb_t *s)
{
    int32_t ids[INST_MAX];
    size_t n = reg_list(ids, INST_MAX);
    sb_printf(s, "[");
    int first = 1;
    for (size_t k = 0; k < n; k++) {
        inst *i = reg_get(ids[k]);
        if (!i) continue;
        resv_stats st;
        inst_stats(i, &st);
        reg_put(i);
        if (!first) sb_printf(s, ",");
        first = 0;
        json_stats(s, &st);
    }
    sb_printf(s, "]");
}

/* ---------------------------------------------------------------- http --- */
static int send_all(int fd, const char *p, size_t n)
{
    while (n) {
        ssize_t k = send(fd, p, n, 0);
        if (k <= 0) { if (k < 0 && errno == EINTR) continue; return -1; }
        p += k;
        n -= (size_t)k;
    }
    return 0;
}

static void respond(int fd, int code, const char *ctype, const char *body, size_t len)
{
    const char *reason = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 403 ? "Forbidden"
                       : code == 404 ? "Not Found" : code == 405 ? "Method Not Allowed" : "Error";
    char head[256];
    int h = snprintf(head, sizeof head,
                     "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
                     "Cache-Control: no-store\r\nConnection: close\r\n\r\n", code, reason, ctype, len);
    if (send_all(fd, head, (size_t)h) == 0 && len) send_all(fd, body, len);
}

static void respond_json(int fd, int code, sb_t *s) { respond(fd, code, "application/json", s->p, s->n); }

static void respond_msg(int fd, int code, const char *msg)
{
    sb_t s = {0};
    sb_printf(&s, "{\"ok\":%s,\"message\":", code == 200 ? "true" : "false");
    sb_str(&s, msg);
    sb_printf(&s, "}");
    respond_json(fd, code, &s);
    free(s.p);
}

static const char *mime(const char *path)
{
    const char *dot = strrchr(path, '.');
    if (!dot) return "application/octet-stream";
    if (!strcmp(dot, ".html")) return "text/html; charset=utf-8";
    if (!strcmp(dot, ".js")) return "text/javascript; charset=utf-8";
    if (!strcmp(dot, ".css")) return "text/css; charset=utf-8";
    if (!strcmp(dot, ".json")) return "application/json";
    if (!strcmp(dot, ".svg")) return "image/svg+xml";
    return "application/octet-stream";
}

static void serve_file(int fd, const char *path, const char *ctype)
{
    int f = open(path, O_RDONLY);
    struct stat sbuf;
    if (f < 0 || fstat(f, &sbuf) || !S_ISREG(sbuf.st_mode)) {
        if (f >= 0) close(f);
        respond_msg(fd, 404, "not found");
        return;
    }
    char *body = malloc((size_t)sbuf.st_size + 1);
    ssize_t got = body ? read(f, body, (size_t)sbuf.st_size) : -1;
    close(f);
    if (got < 0) { free(body); respond_msg(fd, 500, "read failed"); return; }
    respond(fd, 200, ctype ? ctype : mime(path), body, (size_t)got);
    free(body);
}

static void serve_static(int fd, const char *url)
{
    if (!strcmp(url, "/")) url = "/index.html";
    for (const char *p = url; *p; p++)
        if (!isalnum((unsigned char)*p) && !strchr("/._-", *p)) { respond_msg(fd, 400, "bad path"); return; }
    if (strstr(url, "..")) { respond_msg(fd, 400, "bad path"); return; }
    char path[1600];
    snprintf(path, sizeof path, "%s%s", g_webdir, url);
    serve_file(fd, path, NULL);
}

static void serve_events(int fd)
{
    const char *head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                       "Cache-Control: no-store\r\nConnection: keep-alive\r\n\r\n";
    if (send_all(fd, head, strlen(head))) return;

    cursor_t cur[INST_MAX];
    memset(cur, 0, sizeof cur);
    sb_t s = {0};
    for (;;) {
        s.n = 0;
        sb_printf(&s, "data: {\"system\":");
        json_system(&s);
        sb_printf(&s, ",\"instances\":[");
        int32_t ids[INST_MAX];
        size_t n = reg_list(ids, INST_MAX);
        cursor_t next[INST_MAX];
        memset(next, 0, sizeof next);
        int first = 1;
        for (size_t k = 0; k < n; k++) {
            inst *i = reg_get(ids[k]);
            if (!i) continue;
            cursor_t c = {ids[k], 0};
            for (int q = 0; q < INST_MAX; q++) if (cur[q].id == ids[k]) c = cur[q];
            if (!first) sb_printf(&s, ",");
            first = 0;
            json_instance_live(&s, i, &c);
            reg_put(i);
            next[k] = c;
        }
        memcpy(cur, next, sizeof cur);
        sb_printf(&s, "]}\n\n");
        if (send_all(fd, s.p, s.n)) break;
        struct timespec ts = {0, 100 * 1000 * 1000};
        nanosleep(&ts, NULL);
    }
    free(s.p);
}

static int query_int(const char *query, const char *key, int *out)
{
    size_t kl = strlen(key);
    for (const char *p = query; p && *p; ) {
        if (!strncmp(p, key, kl) && p[kl] == '=') { *out = atoi(p + kl + 1); return 0; }
        p = strchr(p, '&');
        if (p) p++;
    }
    return -1;
}

static void route(int fd, const char *method, char *url)
{
    char *query = strchr(url, '?');
    if (query) *query++ = 0;
    else query = "";
    int is_get = !strcmp(method, "GET"), is_post = !strcmp(method, "POST");
    sb_t s = {0};

    if (is_get && !strcmp(url, "/api/system")) {
        json_system(&s);
        respond_json(fd, 200, &s);
    } else if (is_get && !strcmp(url, "/api/instances")) {
        json_instances(&s);
        respond_json(fd, 200, &s);
    } else if (is_get && !strcmp(url, "/api/events")) {
        serve_events(fd);
    } else if (is_post && !strcmp(url, "/api/remove")) {
        int id;
        if (query_int(query, "id", &id)) { respond_msg(fd, 400, "missing id"); return; }
        inst *i = reg_get(id);
        if (!i) { respond_msg(fd, 404, "no such instance"); return; }
        int attached = i->attached;
        reg_put(i);
        if (attached) respond_msg(fd, 403, "instance still attached to a client");
        else { reg_remove(id); respond_msg(fd, 200, "removed"); }
    } else if (is_post && !strcmp(url, "/api/inbox")) {
        int id;
        /* URL-decode the value (%XX, '+'), then keep only [A-Za-z0-9_=,.:-] */
        char cmd[RESV_INBOX_LEN] = "";
        const char *c = strstr(query, "cmd=");
        size_t n = 0;
        for (const char *p = c ? c + 4 : ""; *p && *p != '&' && n + 1 < sizeof cmd; p++) {
            int ch = (unsigned char)*p;
            if (ch == '%' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2])) {
                char hex[3] = {p[1], p[2], 0};
                ch = (int)strtol(hex, NULL, 16);
                p += 2;
            } else if (ch == '+') ch = ' ';
            if (!(isalnum(ch) || strchr("_=,.:-", ch))) { n = 0; break; }
            cmd[n++] = (char)ch;
        }
        cmd[n] = 0;
        if (query_int(query, "id", &id) || !cmd[0]) { respond_msg(fd, 400, "need id and cmd"); return; }
        inst *i = reg_get(id);
        if (!i) { respond_msg(fd, 404, "no such instance"); return; }
        int st = inst_inbox_post(i, cmd);
        reg_put(i);
        if (st) respond_msg(fd, 409, "inbox full");
        else respond_msg(fd, 200, "queued");
    } else if (is_post && !strcmp(url, "/api/personal")) {
        int id;
        char op[16] = "";
        const char *o = strstr(query, "op="), *rp = strstr(query, "rho=");
        if (o) sscanf(o + 3, "%15[a-z]", op);
        double rho = rp ? atof(rp + 4) : 0;
        static const struct { const char *name; uint32_t op; } ops[] = {
            {"learn", RESV_PERS_LEARN_ON}, {"nolearn", RESV_PERS_LEARN_OFF}, {"refit", RESV_PERS_REFIT},
            {"revert", RESV_PERS_REVERT}, {"baseline", RESV_PERS_BASELINE}, {"clear", RESV_PERS_CLEAR}};
        uint32_t code = 0;
        for (size_t k = 0; k < sizeof ops / sizeof ops[0]; k++) if (!strcmp(op, ops[k].name)) code = ops[k].op;
        if (query_int(query, "id", &id) || !code) { respond_msg(fd, 400, "need id and op"); return; }
        inst *i = reg_get(id);
        if (!i) { respond_msg(fd, 404, "no such instance"); return; }
        double v = 0;
        int st = inst_personal(i, code, rho, 0, &v);
        reg_put(i);
        if (st) respond_msg(fd, 409, resv_status_str(st));
        else { sb_printf(&s, "{\"ok\":true,\"value\":"); sb_num(&s, v); sb_printf(&s, "}"); respond_json(fd, 200, &s); }
    } else if (is_get) {
        serve_static(fd, url);
    } else {
        respond_msg(fd, 405, "method not allowed");
    }
    free(s.p);
}

static void *conn_thread(void *arg)
{
    int fd = (int)(intptr_t)arg;
    char req[4096];
    size_t n = 0;
    while (n < sizeof req - 1) {
        ssize_t k = recv(fd, req + n, sizeof req - 1 - n, 0);
        if (k <= 0) break;
        n += (size_t)k;
        req[n] = 0;
        if (strstr(req, "\r\n\r\n")) break;
    }
    req[n] = 0;
    char method[8], url[1024];
    if (sscanf(req, "%7s %1023s", method, url) == 2) route(fd, method, url);
    close(fd);
    return NULL;
}

static void low_priority_attr(pthread_attr_t *attr)
{
    pthread_attr_init(attr);
#ifdef __QNXNTO__
    struct sched_param sp = { .sched_priority = HTTP_PRIO };
    pthread_attr_setinheritsched(attr, PTHREAD_EXPLICIT_SCHED);
    pthread_attr_setschedpolicy(attr, SCHED_RR);
    pthread_attr_setschedparam(attr, &sp);
#endif
}

static void *accept_thread(void *arg)
{
    int lfd = (int)(intptr_t)arg;
    pthread_attr_t attr;
    low_priority_attr(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    for (;;) {
        int fd = accept(lfd, NULL, NULL);
        if (fd < 0) { if (errno == EINTR) continue; break; }
        pthread_t t;
        if (pthread_create(&t, &attr, conn_thread, (void *)(intptr_t)fd)) close(fd);
    }
    return NULL;
}

int http_start(int port, const char *webdir, const char *bindir)
{
    g_webdir = webdir;
    (void)bindir;
    g_start_ns = now_ns();
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)port);
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(fd, (struct sockaddr *)&a, sizeof a) || listen(fd, 16)) { close(fd); return -1; }
    pthread_t t;
    pthread_attr_t attr;
    low_priority_attr(&attr);
    return pthread_create(&t, &attr, accept_thread, (void *)(intptr_t)fd) ? -1 : 0;
}
