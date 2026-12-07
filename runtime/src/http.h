#ifndef RESV_HTTP_H
#define RESV_HTTP_H

/* Start the dashboard server on a background thread. Returns 0 on success. */
int http_start(int port, const char *webdir, const char *bindir);

#endif
