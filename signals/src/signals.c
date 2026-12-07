#include "resv_signals.h"

#include <math.h>
#include <stdlib.h>

static double mg_rhs(double x, double xd)
{
    return 0.2 * xd / (1.0 + pow(xd, 10.0)) - 0.1 * x;
}

int resv_sig_mackey_glass(double *out, size_t n, double tau, double sample_dt)
{
    const double dt = 0.1;
    if (!out || tau <= 0 || sample_dt < dt) return -1;
    const size_t lag = (size_t)lround(tau / dt);          /* history length in steps */
    const size_t every = (size_t)lround(sample_dt / dt);
    const size_t transient = 3000;                         /* steps discarded (300 time units) */

    double *hist = malloc((lag + 1) * sizeof *hist);       /* ring buffer of x */
    if (!hist) return -1;
    for (size_t i = 0; i <= lag; i++) hist[i] = 1.2;
    size_t head = 0;                                       /* index of x(t) */
    double x = 1.2;

    for (size_t step = 0, k = 0; k < n; step++) {
        /* delayed values at t - tau and t - tau + dt (midpoint by linear interp) */
        double xd0 = hist[(head + 1) % (lag + 1)];
        double xd1 = hist[(head + 2) % (lag + 1)];
        double xdm = 0.5 * (xd0 + xd1);
        double k1 = mg_rhs(x, xd0);
        double k2 = mg_rhs(x + 0.5 * dt * k1, xdm);
        double k3 = mg_rhs(x + 0.5 * dt * k2, xdm);
        double k4 = mg_rhs(x + dt * k3, xd1);
        x += dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4);
        head = (head + 1) % (lag + 1);
        hist[head] = x;
        if (step >= transient && (step - transient) % every == 0) out[k++] = x;
    }
    free(hist);
    return 0;
}

static void lorenz_rhs(const double s[3], double d[3])
{
    d[0] = 10.0 * (s[1] - s[0]);
    d[1] = s[0] * (28.0 - s[2]) - s[1];
    d[2] = s[0] * s[1] - (8.0 / 3.0) * s[2];
}

int resv_sig_lorenz(double *xyz, size_t n, double sample_dt)
{
    const double dt = 0.005;
    if (!xyz || sample_dt < dt) return -1;
    const size_t every = (size_t)lround(sample_dt / dt);
    const size_t transient = 4000;
    double s[3] = {1.0, 1.0, 1.0}, k1[3], k2[3], k3[3], k4[3], t[3];

    for (size_t step = 0, k = 0; k < n; step++) {
        lorenz_rhs(s, k1);
        for (int i = 0; i < 3; i++) t[i] = s[i] + 0.5 * dt * k1[i];
        lorenz_rhs(t, k2);
        for (int i = 0; i < 3; i++) t[i] = s[i] + 0.5 * dt * k2[i];
        lorenz_rhs(t, k3);
        for (int i = 0; i < 3; i++) t[i] = s[i] + dt * k3[i];
        lorenz_rhs(t, k4);
        for (int i = 0; i < 3; i++) s[i] += dt / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
        if (step >= transient && (step - transient) % every == 0) {
            xyz[3 * k + 0] = s[0];
            xyz[3 * k + 1] = s[1];
            xyz[3 * k + 2] = s[2];
            k++;
        }
    }
    return 0;
}

void resv_sig_standardize(double *v, size_t n, size_t stride, double *mean_out, double *std_out)
{
    double mean = 0, var = 0;
    for (size_t i = 0; i < n; i++) mean += v[i * stride];
    mean /= n ? n : 1;
    for (size_t i = 0; i < n; i++) { double d = v[i * stride] - mean; var += d * d; }
    double sd = sqrt(var / (n ? n : 1));
    if (sd == 0) sd = 1;
    for (size_t i = 0; i < n; i++) v[i * stride] = (v[i * stride] - mean) / sd;
    if (mean_out) *mean_out = mean;
    if (std_out) *std_out = sd;
}
