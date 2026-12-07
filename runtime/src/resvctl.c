/*
 * resvctl: operator commands for resvd instances (run it in a shell on the QNX target).
 *
 *   resvctl list                       instances with readout mode and personal samples
 *   resvctl learn    <id>              start collecting personal samples (RUN rows with truth)
 *   resvctl nolearn  <id>              stop collecting
 *   resvctl refit    <id> [rho]        solve and install a personal readout (prior strength rho, default 10)
 *   resvctl revert   <id>              go back to the stored baseline readout
 *   resvctl baseline <id>              make the current readout the new baseline
 *   resvctl clear    <id>              drop the collected samples
 */
#include "resv_client.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *mode(const resv_stats *s)
{
    return s->readout_mode < 0 ? "untrained" : s->readout_mode ? "personal" : "baseline";
}

static void show(const resv_stats *s)
{
    printf("%3d  %-20s %-9s %s  N=%-5u samples %-7llu", s->id, s->name, mode(s), s->learning ? "learning" : "        ",
           s->config.size, (unsigned long long)s->personal_n);
    if (s->readout_mode == 1) printf(" rho %-6g refit %.2f ms", s->personal_rho, s->refit_ms);
    if (s->personal_bytes) printf(" accum %.1f KB", s->personal_bytes / 1024.0);
    printf("  rmse %.4g  [%s]\n", s->rmse, s->status);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: resvctl list | learn|nolearn|refit|revert|baseline|clear <id> [rho]\n");
        return 2;
    }
    resvc *c;
    int st = resvc_open(&c);
    if (st) { fprintf(stderr, "resvctl: cannot reach resvd: %s\n", resvc_strerror(st)); return 1; }

    if (!strcmp(argv[1], "list")) {
        int32_t ids[64];
        size_t n = 0;
        if ((st = resvc_list(c, ids, 64, &n))) goto fail;
        for (size_t k = 0; k < n; k++) {
            resv_stats s;
            if (!resvc_stats(c, ids[k], &s)) show(&s);
        }
        resvc_close(c);
        return 0;
    }
    static const struct { const char *name; uint32_t op; } ops[] = {
        {"learn", RESV_PERS_LEARN_ON}, {"nolearn", RESV_PERS_LEARN_OFF}, {"refit", RESV_PERS_REFIT},
        {"revert", RESV_PERS_REVERT}, {"baseline", RESV_PERS_BASELINE}, {"clear", RESV_PERS_CLEAR}};
    uint32_t op = 0;
    for (size_t k = 0; k < sizeof ops / sizeof ops[0]; k++) if (!strcmp(argv[1], ops[k].name)) op = ops[k].op;
    if (!op || argc < 3) { fprintf(stderr, "resvctl: unknown command or missing id\n"); return 2; }
    int32_t id = atoi(argv[2]);
    double rho = argc > 3 ? atof(argv[3]) : 0, ms = 0;
    if ((st = resvc_personal(c, id, op, rho, &ms))) goto fail;
    resv_stats s;
    if (!resvc_stats(c, id, &s)) show(&s);
    if (op == RESV_PERS_REFIT) printf("refit solved in %.2f ms\n", ms);
    resvc_close(c);
    return 0;
fail:
    fprintf(stderr, "resvctl %s: %s\n", argv[1], resvc_strerror(st));
    resvc_close(c);
    return 1;
}
