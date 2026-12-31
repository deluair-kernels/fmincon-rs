#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef N
#define N 65
#endif
static double src[N][N], a[N][N], b[N];

static void kernel(void) {
    memcpy(a, src, sizeof a);
    memset(b, 0, sizeof b);
    b[N-1] = 1;
    for (int k = 0; k < N; ++k) {
        int p = k;
        for (int i = k+1; i < N; ++i)
            if (fabs(a[i][k]) > fabs(a[p][k])) p = i;
        if (p != k) {
            for (int j = k; j < N; ++j) {
                double t = a[k][j]; a[k][j] = a[p][j]; a[p][j] = t;
            }
            double t = b[k]; b[k] = b[p]; b[p] = t;
        }
        if (!isfinite(a[k][k]) || a[k][k] == 0) abort();
        for (int i = k+1; i < N; ++i) {
            double f = a[i][k] / a[k][k];
            if (f == 0) continue;
            for (int j = k+1; j < N; ++j) a[i][j] -= f*a[k][j];
            b[i] -= f*b[k];
        }
    }
    for (int i = N-1; i >= 0; --i) {
        double sum = 0;
        for (int j = i+1; j < N; ++j) sum += a[i][j]*b[j];
        b[i] = (b[i]-sum)/a[i][i];
        if (!isfinite(b[i])) abort();
    }
}

int main(void) {
    for (int i = 0; i < N-1; ++i) {
        for (int j = 0; j < N-1; ++j) src[i][j] = 1.0/(1+abs(i-j));
        src[i][N-1] = src[N-1][i] = 1;
    }
    for (int run = 0; run < 10; ++run) {
        struct timespec s,e;
        clock_gettime(CLOCK_MONOTONIC,&s);
        for (int i = 0; i < 2000; ++i) {
            kernel();
            __asm__ volatile("" ::: "memory");
        }
        clock_gettime(CLOCK_MONOTONIC,&e);
        printf("%.17g\n", ((e.tv_sec-s.tv_sec)+(e.tv_nsec-s.tv_nsec)*1e-9)/2000);
    }
    for (int i = 0; i < N; ++i) printf("%c%.17g", i ? ',' : '[', b[i]);
    puts("]");
}
