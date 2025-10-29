#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#if defined(_WIN32)
#include <windows.h>

double now_seconds() {
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
}

#else
double now_seconds() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
#endif

int main(int argc, char** argv) {
    int N = 256;
    int runs = 3;
    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) runs = atoi(argv[2]);

    double *A = (double*)malloc(sizeof(double) * N * N);
    double *B = (double*)malloc(sizeof(double) * N * N);
    double *C = (double*)malloc(sizeof(double) * N * N);

    if (!A || !B || !C) { printf("alloc fail\n"); return 1; }

    for (int i = 0; i < N*N; i++) {
        A[i] = (i % 7) + 1.0;
        B[i] = (i % 13) + 2.0;
        C[i] = 0.0;
    }

    double best = 1e300;
    double total = 0.0;

    for (int r = 0; r < runs; r++) {
        for (int i = 0; i < N*N; i++) C[i] = 0.0;

        double t0 = now_seconds();
        for (int i = 0; i < N; i++) {
            for (int k = 0; k < N; k++) {
                double aik = A[i*N + k];
                for (int j = 0; j < N; j++) {
                    C[i*N + j] += aik * B[k*N + j];
                }
            }
        }
        double t1 = now_seconds();

        double dt = t1 - t0;
        if (dt < best) best = dt;
        total += dt;
    }

    double chk = 0.0;
    for (int i = 0; i < N*N; i++) chk += C[i];

    printf("N=%d runs=%d best=%.9f mean=%.9f checksum=%.6f\n",
           N, runs, best, total/runs, chk);

    free(A); free(B); free(C);
    return 0;
}
