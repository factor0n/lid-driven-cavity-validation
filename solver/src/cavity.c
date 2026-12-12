/*
 * cavity.c -- 2D incompressible Navier-Stokes solver for the lid-driven cavity.
 *
 * Discretisation
 *   - Staggered MAC grid, N x N cells on the unit square, h = 1/N.
 *     u(i,j) at (i h, (j+1/2) h), i = 0..N    (x-faces)
 *     v(i,j) at ((i+1/2) h, j h), j = 0..N    (y-faces)
 *     p(i,j) at ((i+1/2) h, (j+1/2) h)        (cell centres)
 *   - Second-order central differences for convection (conservative form)
 *     and diffusion; explicit Euler in time.
 *   - Chorin projection: F,G = intermediate velocities, then
 *        -lap(p) = -div(F,G)/dt  (homogeneous Neumann),  u = F - dt grad p.
 *   - Poisson equation solved with Jacobi-preconditioned conjugate gradient,
 *     warm-started from the previous pressure, mean value removed.
 *
 * Parallelism
 *   - MPI: 1D slab decomposition in y (rows of cells), one ghost row per side.
 *   - OpenMP: loop-level parallelism inside each slab.
 *
 *   - Poisson: direct DCT solver (FFTW, MPI_Alltoall transpose) by default,
 *     or Jacobi-PCG with -poisson cg.
 *
 * Usage
 *   mpirun -np P ./cavity -N 128 -Re 400 [-tol 1e-5] [-tmax 200]
 *          [-steps K] [-cfl 0.8] [-out DIR] [-quiet]
 *   -steps K runs exactly K time steps (benchmark mode, no steady test).
 */
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <fftw3.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int N;          /* cells per direction                       */
    double Re, h, dt;
    int rank, size;
    int j0, j1;     /* owned cell rows [j0, j1)                  */
    int nloc;       /* j1 - j0                                   */
    int up, down;   /* neighbour ranks (MPI_PROC_NULL at walls)  */
    /* fields, row-major, local row index jl = j - j0 + 1, jl = 0..nloc+1 */
    int wu, wv, wp; /* row widths                                */
    double *u, *v, *p, *F, *G, *un, *vn;
    double *rhs, *r, *z, *d, *q, *diag;
    long cg_iters_total;
    /* spectral (DCT) Poisson solver */
    int use_dct;
    double *ta, *tb, *tc, *lam;   /* transpose buffers, 1D eigenvalues */
    fftw_plan fwd_x, inv_x, fwd_y, inv_y;
    double t_poisson, t_comm;     /* profiling accumulators (s)        */
} Solver;

/* index helpers: u has width N+1 (i=0..N); v and p have ghost columns
   i=-1..N stored at offset +1, width N+2. */
#define U(a, i, jl) (a)[(size_t)(jl) * S->wu + (i)]
#define V(a, i, jl) (a)[(size_t)(jl) * S->wv + (i) + 1]
#define P(a, i, jl) (a)[(size_t)(jl) * S->wp + (i) + 1]

static double *alloc0(size_t n) {
    double *a = calloc(n, sizeof(double));
    if (!a) { fprintf(stderr, "allocation failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    return a;
}

/* exchange one ghost row on each side for an array of given width */
static void halo(Solver *S, double *a, int w) {
    MPI_Sendrecv(a + (size_t)S->nloc * w, w, MPI_DOUBLE, S->up, 0,
                 a, w, MPI_DOUBLE, S->down, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(a + (size_t)1 * w, w, MPI_DOUBLE, S->down, 1,
                 a + (size_t)(S->nloc + 1) * w, w, MPI_DOUBLE, S->up, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

/* ghost cells encoding the no-slip / moving-lid conditions */
static void apply_bc(Solver *S, double *u, double *v) {
    const int N = S->N;
    /* side walls: u = 0 on i = 0 and i = N; v ghost columns mirror */
    for (int jl = 0; jl <= S->nloc + 1; ++jl) {
        U(u, 0, jl) = 0.0;
        U(u, N, jl) = 0.0;
        V(v, -1, jl) = -V(v, 0, jl);
        V(v, N, jl) = -V(v, N - 1, jl);
    }
    if (S->down == MPI_PROC_NULL) {          /* bottom wall, j = 0 */
        for (int i = 0; i <= N; ++i) U(u, i, 0) = -U(u, i, 1);
        for (int i = -1; i <= N; ++i) V(v, i, 1) = 0.0;
    }
    if (S->up == MPI_PROC_NULL) {            /* lid, y = 1, u = 1 */
        int jl = S->nloc + 1;
        for (int i = 0; i <= N; ++i) U(u, i, jl) = 2.0 - U(u, i, jl - 1);
        for (int i = -1; i <= N; ++i) V(v, i, jl) = 0.0;  /* v(j=N) = 0 */
    }
}

static double dot(Solver *S, const double *a, const double *b) {
    double s = 0.0;
    const int N = S->N;
#pragma omp parallel for reduction(+ : s) schedule(static)
    for (int jl = 1; jl <= S->nloc; ++jl)
        for (int i = 0; i < N; ++i) s += P(a, i, jl) * P(b, i, jl);
    double g;
    MPI_Allreduce(&s, &g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return g;
}

/* q = A x, A = -lap with homogeneous Neumann conditions (scaled by h^2) */
static void apply_A(Solver *S, double *x, double *q) {
    const int N = S->N;
    halo(S, x, S->wp);
    const int bottom = (S->down == MPI_PROC_NULL), top = (S->up == MPI_PROC_NULL);
#pragma omp parallel for schedule(static)
    for (int jl = 1; jl <= S->nloc; ++jl) {
        const int hasS = !(bottom && jl == 1), hasN = !(top && jl == S->nloc);
        for (int i = 0; i < N; ++i) {
            double c = P(x, i, jl), s = 0.0;
            if (i > 0)     s += c - P(x, i - 1, jl);
            if (i < N - 1) s += c - P(x, i + 1, jl);
            if (hasS)      s += c - P(x, i, jl - 1);
            if (hasN)      s += c - P(x, i, jl + 1);
            P(q, i, jl) = s;
        }
    }
}

static void remove_mean(Solver *S, double *a) {
    const int N = S->N;
    double s = 0.0, g;
#pragma omp parallel for reduction(+ : s)
    for (int jl = 1; jl <= S->nloc; ++jl)
        for (int i = 0; i < N; ++i) s += P(a, i, jl);
    MPI_Allreduce(&s, &g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    g /= (double)N * N;
#pragma omp parallel for
    for (int jl = 1; jl <= S->nloc; ++jl)
        for (int i = 0; i < N; ++i) P(a, i, jl) -= g;
}

/* Preconditioned CG on A p = rhs (rhs already scaled by h^2, zero mean). */
static int pcg(Solver *S, double rtol, int maxit) {
    const int N = S->N;
    double *p = S->p, *r = S->r, *z = S->z, *d = S->d, *q = S->q;
    apply_A(S, p, q);
#pragma omp parallel for
    for (int jl = 1; jl <= S->nloc; ++jl)
        for (int i = 0; i < N; ++i) P(r, i, jl) = P(S->rhs, i, jl) - P(q, i, jl);
    remove_mean(S, r);
    double bnorm = sqrt(dot(S, S->rhs, S->rhs));
    double tol = rtol * (bnorm > 1e-300 ? bnorm : 1.0);
    double rn = sqrt(dot(S, r, r));
    if (rn <= tol) return 0;
#pragma omp parallel for
    for (int jl = 1; jl <= S->nloc; ++jl)
        for (int i = 0; i < N; ++i) {
            P(z, i, jl) = P(r, i, jl) / P(S->diag, i, jl);
            P(d, i, jl) = P(z, i, jl);
        }
    double rz = dot(S, r, z);
    int it;
    for (it = 1; it <= maxit; ++it) {
        apply_A(S, d, q);
        double alpha = rz / dot(S, d, q);
#pragma omp parallel for
        for (int jl = 1; jl <= S->nloc; ++jl)
            for (int i = 0; i < N; ++i) {
                P(p, i, jl) += alpha * P(d, i, jl);
                P(r, i, jl) -= alpha * P(q, i, jl);
                P(z, i, jl) = P(r, i, jl) / P(S->diag, i, jl);
            }
        rn = sqrt(dot(S, r, r));
        if (rn <= tol) break;
        double rz_new = dot(S, r, z), beta = rz_new / rz;
        rz = rz_new;
#pragma omp parallel for
        for (int jl = 1; jl <= S->nloc; ++jl)
            for (int i = 0; i < N; ++i) P(d, i, jl) = P(z, i, jl) + beta * P(d, i, jl);
    }
    remove_mean(S, p);
    return it;
}

/*
 * Direct Poisson solver. The cell-centred Neumann Laplacian is diagonalised by
 * the DCT-II: eigenvectors cos(pi k (i+1/2)/N), eigenvalues 2 - 2 cos(pi k/N).
 *   1. DCT-II along x on owned rows (contiguous),
 *   2. global transpose (MPI_Alltoall) so each rank owns N/P wavenumbers k
 *      with all rows j,
 *   3. DCT-II along y, divide by lam_k + lam_l (mode (0,0) set to 0),
 *      DCT-III along y, transpose back, DCT-III along x, scale by 1/(2N)^2.
 * Requires N % P == 0.
 */
static void dct_setup(Solver *S) {
    const int N = S->N, nl = S->nloc;
    S->ta = fftw_alloc_real((size_t)N * nl);
    S->tb = fftw_alloc_real((size_t)N * nl);
    S->tc = fftw_alloc_real((size_t)N * nl);
    S->lam = alloc0(N);
    for (int k = 0; k < N; ++k) S->lam[k] = 2.0 - 2.0 * cos(M_PI * k / N);
    int n[1] = {N};
    fftw_r2r_kind k10[1] = {FFTW_REDFT10}, k01[1] = {FFTW_REDFT01};
    /* nl transforms of length N, contiguous (rows of ta / columns-as-rows of tc) */
    S->fwd_x = fftw_plan_many_r2r(1, n, nl, S->ta, NULL, 1, N, S->ta, NULL, 1, N, k10, FFTW_MEASURE);
    S->inv_x = fftw_plan_many_r2r(1, n, nl, S->ta, NULL, 1, N, S->ta, NULL, 1, N, k01, FFTW_MEASURE);
    S->fwd_y = fftw_plan_many_r2r(1, n, nl, S->tc, NULL, 1, N, S->tc, NULL, 1, N, k10, FFTW_MEASURE);
    S->inv_y = fftw_plan_many_r2r(1, n, nl, S->tc, NULL, 1, N, S->tc, NULL, 1, N, k01, FFTW_MEASURE);
}

/* ta[jl][k] (rows local)  <->  tc[kl][j] (wavenumbers local) */
static void transpose_fwd(Solver *S) {
    const int N = S->N, nl = S->nloc, P = S->size;
    /* pack: block q = columns [q nl, (q+1) nl) of every local row */
    for (int q = 0; q < P; ++q)
        for (int jl = 0; jl < nl; ++jl)
            memcpy(S->tb + ((size_t)q * nl + jl) * nl, S->ta + (size_t)jl * N + (size_t)q * nl,
                   nl * sizeof(double));
    double t = MPI_Wtime();
    MPI_Alltoall(S->tb, nl * nl, MPI_DOUBLE, S->ta, nl * nl, MPI_DOUBLE, MPI_COMM_WORLD);
    S->t_comm += MPI_Wtime() - t;
    /* block from rank q: rows j = q nl + jl, my columns kl -> tc[kl][j] */
    for (int q = 0; q < P; ++q)
        for (int jl = 0; jl < nl; ++jl)
            for (int kl = 0; kl < nl; ++kl)
                S->tc[(size_t)kl * N + (size_t)q * nl + jl] = S->ta[((size_t)q * nl + jl) * nl + kl];
}

static void transpose_bwd(Solver *S) {
    const int N = S->N, nl = S->nloc, P = S->size;
    for (int q = 0; q < P; ++q)
        for (int jl = 0; jl < nl; ++jl)
            for (int kl = 0; kl < nl; ++kl)
                S->tb[((size_t)q * nl + jl) * nl + kl] = S->tc[(size_t)kl * N + (size_t)q * nl + jl];
    double t = MPI_Wtime();
    MPI_Alltoall(S->tb, nl * nl, MPI_DOUBLE, S->ta, nl * nl, MPI_DOUBLE, MPI_COMM_WORLD);
    S->t_comm += MPI_Wtime() - t;
    /* block from rank q holds its wavenumbers for my rows */
    for (int q = 0; q < P; ++q)
        for (int jl = 0; jl < nl; ++jl)
            memcpy(S->tb + (size_t)jl * N + (size_t)q * nl, S->ta + ((size_t)q * nl + jl) * nl,
                   nl * sizeof(double));
    memcpy(S->ta, S->tb, (size_t)N * nl * sizeof(double));
}

static void poisson_dct(Solver *S) {
    const int N = S->N, nl = S->nloc;
    for (int jl = 0; jl < nl; ++jl)
        memcpy(S->ta + (size_t)jl * N, &P(S->rhs, 0, jl + 1), N * sizeof(double));
    fftw_execute(S->fwd_x);
    transpose_fwd(S);
    fftw_execute(S->fwd_y);
    const int k0 = S->rank * nl;
    for (int kl = 0; kl < nl; ++kl)
        for (int l = 0; l < N; ++l) {
            double e = S->lam[k0 + kl] + S->lam[l];
            S->tc[(size_t)kl * N + l] = (e > 1e-14) ? S->tc[(size_t)kl * N + l] / e : 0.0;
        }
    fftw_execute(S->inv_y);
    transpose_bwd(S);
    fftw_execute(S->inv_x);
    const double sc = 1.0 / (4.0 * N * N);
    for (int jl = 0; jl < nl; ++jl)
        for (int i = 0; i < N; ++i) P(S->p, i, jl + 1) = S->ta[(size_t)jl * N + i] * sc;
}

/* One Chorin step. Returns max |du/dt| over the local domain (global after reduce). */
static double step(Solver *S) {
    const int N = S->N, nloc = S->nloc;
    const double h = S->h, dt = S->dt, nu = 1.0 / S->Re, ih = 1.0 / h, ih2 = ih * ih;
    double *u = S->u, *v = S->v, *F = S->F, *G = S->G;
    const int bottom = (S->down == MPI_PROC_NULL);

    /* ---- intermediate velocities ---- */
#pragma omp parallel for schedule(static)
    for (int jl = 1; jl <= nloc; ++jl) {
        for (int i = 1; i < N; ++i) {
            double uc = U(u, i, jl);
            double lap = (U(u, i + 1, jl) - 2 * uc + U(u, i - 1, jl)
                        + U(u, i, jl + 1) - 2 * uc + U(u, i, jl - 1)) * ih2;
            double ue = 0.5 * (uc + U(u, i + 1, jl)), uw = 0.5 * (U(u, i - 1, jl) + uc);
            double du2dx = (ue * ue - uw * uw) * ih;
            double vn_ = 0.5 * (V(v, i - 1, jl + 1) + V(v, i, jl + 1));
            double vs_ = 0.5 * (V(v, i - 1, jl) + V(v, i, jl));
            double un_ = 0.5 * (uc + U(u, i, jl + 1)), us_ = 0.5 * (U(u, i, jl - 1) + uc);
            double duvdy = (vn_ * un_ - vs_ * us_) * ih;
            U(F, i, jl) = uc + dt * (nu * lap - du2dx - duvdy);
        }
        U(F, 0, jl) = 0.0;
        U(F, N, jl) = 0.0;
        /* v rows owned: j = j0..j1-1 (local 1..nloc); j = 0 is the wall */
        const int wall = bottom && jl == 1;
        for (int i = 0; i < N; ++i) {
            if (wall) { V(G, i, jl) = 0.0; continue; }
            double vc = V(v, i, jl);
            double lap = (V(v, i + 1, jl) - 2 * vc + V(v, i - 1, jl)
                        + V(v, i, jl + 1) - 2 * vc + V(v, i, jl - 1)) * ih2;
            double vn_ = 0.5 * (vc + V(v, i, jl + 1)), vs_ = 0.5 * (V(v, i, jl - 1) + vc);
            double dv2dy = (vn_ * vn_ - vs_ * vs_) * ih;
            double ue = 0.5 * (U(u, i + 1, jl - 1) + U(u, i + 1, jl));
            double uw = 0.5 * (U(u, i, jl - 1) + U(u, i, jl));
            double ve = 0.5 * (vc + V(v, i + 1, jl)), vw = 0.5 * (V(v, i - 1, jl) + vc);
            double duvdx = (ue * ve - uw * vw) * ih;
            V(G, i, jl) = vc + dt * (nu * lap - dv2dy - duvdx);
        }
    }
    /* G at row j1 is needed for the divergence of the top owned cell row */
    halo(S, G, S->wv);
    if (S->up == MPI_PROC_NULL)
        for (int i = 0; i < N; ++i) V(G, i, nloc + 1) = 0.0;

    /* ---- pressure Poisson: -lap p = -div(F,G)/dt, scaled by h^2 ---- */
#pragma omp parallel for schedule(static)
    for (int jl = 1; jl <= nloc; ++jl)
        for (int i = 0; i < N; ++i) {
            double div = (U(F, i + 1, jl) - U(F, i, jl) + V(G, i, jl + 1) - V(G, i, jl)) * ih;
            P(S->rhs, i, jl) = -div / dt * h * h;
        }
    remove_mean(S, S->rhs);
    double tp = MPI_Wtime();
    if (S->use_dct) poisson_dct(S);
    else S->cg_iters_total += pcg(S, 1e-8, 20000);
    S->t_poisson += MPI_Wtime() - tp;
    halo(S, S->p, S->wp);

    /* ---- projection + steady-state monitor ---- */
    double res = 0.0;
#pragma omp parallel for reduction(max : res) schedule(static)
    for (int jl = 1; jl <= nloc; ++jl) {
        for (int i = 1; i < N; ++i) {
            double un = U(F, i, jl) - dt * (P(S->p, i, jl) - P(S->p, i - 1, jl)) * ih;
            double d = fabs(un - U(u, i, jl));
            if (d > res) res = d;
            U(S->un, i, jl) = un;
        }
        const int wall = bottom && jl == 1;
        for (int i = 0; i < N; ++i) {
            double vn = wall ? 0.0 : V(G, i, jl) - dt * (P(S->p, i, jl) - P(S->p, i, jl - 1)) * ih;
            double d = fabs(vn - V(v, i, jl));
            if (d > res) res = d;
            V(S->vn, i, jl) = vn;
        }
    }
#pragma omp parallel for schedule(static)
    for (int jl = 1; jl <= nloc; ++jl) {
        for (int i = 1; i < N; ++i) U(u, i, jl) = U(S->un, i, jl);
        for (int i = 0; i < N; ++i) V(v, i, jl) = V(S->vn, i, jl);
    }
    halo(S, u, S->wu);
    halo(S, v, S->wv);
    apply_bc(S, u, v);
    double g;
    MPI_Allreduce(&res, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return g / dt;
}

/* Gather a field (owned rows, nx values each, column offset off) to rank 0. */
static double *gather_rows(Solver *S, double *a, int w, int off, int nx, int extra_top) {
    int nrows = S->nloc + ((extra_top && S->up == MPI_PROC_NULL) ? 1 : 0);
    double *send = alloc0((size_t)nrows * nx);
    for (int r = 0; r < nrows; ++r)
        memcpy(send + (size_t)r * nx, a + (size_t)(r + 1) * w + off, nx * sizeof(double));
    int *cnt = NULL, *dsp = NULL;
    double *out = NULL;
    int mycnt = nrows * nx;
    if (S->rank == 0) { cnt = malloc(S->size * sizeof(int)); dsp = malloc(S->size * sizeof(int)); }
    MPI_Gather(&mycnt, 1, MPI_INT, cnt, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (S->rank == 0) {
        int tot = 0;
        for (int k = 0; k < S->size; ++k) { dsp[k] = tot; tot += cnt[k]; }
        out = alloc0(tot);
    }
    MPI_Gatherv(send, mycnt, MPI_DOUBLE, out, cnt, dsp, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    free(send); free(cnt); free(dsp);
    return out;
}

static void write_output(Solver *S, const char *dir, double t, long nsteps,
                         double res, double wall) {
    const int N = S->N;
    /* u: N rows x (N+1); v: (N+1) rows x N; p: N rows x N */
    double *ug = gather_rows(S, S->u, S->wu, 0, N + 1, 0);
    double *vg = gather_rows(S, S->v, S->wv, 1, N, 1);
    double *pg = gather_rows(S, S->p, S->wp, 1, N, 0);
    if (S->rank == 0) {
        char fn[512];
        mkdir(dir, 0755);
        /* vertical centreline x = 0.5: u(N/2, j) exactly on the u-grid */
        snprintf(fn, sizeof fn, "%s/u_vertical.dat", dir);
        FILE *f = fopen(fn, "w");
        fprintf(f, "# y u(x=0.5,y)\n0.0 0.0\n");
        for (int j = 0; j < N; ++j)
            fprintf(f, "%.10f %.12e\n", (j + 0.5) / N, ug[(size_t)j * (N + 1) + N / 2]);
        fprintf(f, "1.0 1.0\n");
        fclose(f);
        /* horizontal centreline y = 0.5: v(i, N/2) exactly on the v-grid */
        snprintf(fn, sizeof fn, "%s/v_horizontal.dat", dir);
        f = fopen(fn, "w");
        fprintf(f, "# x v(x,y=0.5)\n0.0 0.0\n");
        for (int i = 0; i < N; ++i)
            fprintf(f, "%.10f %.12e\n", (i + 0.5) / N, vg[(size_t)(N / 2) * N + i]);
        fprintf(f, "1.0 0.0\n");
        fclose(f);
        /* cell-centred fields for plotting (legacy VTK, ParaView-ready) */
        snprintf(fn, sizeof fn, "%s/fields.vtk", dir);
        f = fopen(fn, "w");
        fprintf(f, "# vtk DataFile Version 3.0\ncavity Re=%g N=%d\nASCII\n", S->Re, N);
        fprintf(f, "DATASET STRUCTURED_POINTS\nDIMENSIONS %d %d 1\n", N, N);
        fprintf(f, "ORIGIN %.10f %.10f 0\nSPACING %.10f %.10f 1\n", 0.5 / N, 0.5 / N, 1.0 / N, 1.0 / N);
        fprintf(f, "POINT_DATA %d\nVECTORS U double\n", N * N);
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i) {
                double uc = 0.5 * (ug[(size_t)j * (N + 1) + i] + ug[(size_t)j * (N + 1) + i + 1]);
                double vc = 0.5 * (vg[(size_t)j * N + i] + vg[(size_t)(j + 1) * N + i]);
                fprintf(f, "%.10e %.10e 0\n", uc, vc);
            }
        fprintf(f, "SCALARS p double 1\nLOOKUP_TABLE default\n");
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i) fprintf(f, "%.10e\n", pg[(size_t)j * N + i]);
        fclose(f);
        snprintf(fn, sizeof fn, "%s/run.json", dir);
        f = fopen(fn, "w");
        int nthreads = 1;
#ifdef _OPENMP
        nthreads = omp_get_max_threads();
#endif
        fprintf(f, "{\"code\": \"chorin\", \"N\": %d, \"Re\": %g, \"dt\": %.10e, \"t_final\": %.6f,"
                   " \"steps\": %ld, \"residual\": %.6e, \"wall_s\": %.6f, \"mpi\": %d,"
                   " \"omp\": %d, \"poisson\": \"%s\", \"cg_iters_total\": %ld,"
                   " \"t_poisson_s\": %.6f, \"t_alltoall_s\": %.6f}\n",
                N, S->Re, S->dt, t, nsteps, res, wall, S->size, nthreads,
                S->use_dct ? "dct" : "cg", S->cg_iters_total, S->t_poisson, S->t_comm);
        fclose(f);
    }
    free(ug); free(vg); free(pg);
}

int main(int argc, char **argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    Solver sol;
    memset(&sol, 0, sizeof sol);
    Solver *S = &sol;
    MPI_Comm_rank(MPI_COMM_WORLD, &S->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &S->size);

    int N = 64, quiet = 0;
    long fixed_steps = -1;
    double Re = 100, tol = 1e-5, tmax = 300, cfl = 0.8;
    const char *out = "out";
    S->use_dct = 1;   /* default: direct spectral Poisson solver */
    for (int k = 1; k < argc; ++k) {
        if (!strcmp(argv[k], "-N") && k + 1 < argc) N = atoi(argv[++k]);
        else if (!strcmp(argv[k], "-Re") && k + 1 < argc) Re = atof(argv[++k]);
        else if (!strcmp(argv[k], "-tol") && k + 1 < argc) tol = atof(argv[++k]);
        else if (!strcmp(argv[k], "-tmax") && k + 1 < argc) tmax = atof(argv[++k]);
        else if (!strcmp(argv[k], "-steps") && k + 1 < argc) fixed_steps = atol(argv[++k]);
        else if (!strcmp(argv[k], "-cfl") && k + 1 < argc) cfl = atof(argv[++k]);
        else if (!strcmp(argv[k], "-out") && k + 1 < argc) out = argv[++k];
        else if (!strcmp(argv[k], "-quiet")) quiet = 1;
        else if (!strcmp(argv[k], "-poisson") && k + 1 < argc) S->use_dct = strcmp(argv[++k], "cg") != 0;
    }
    if (S->use_dct && N % S->size) {
        if (!S->rank) fprintf(stderr, "DCT Poisson solver requires N %% nprocs == 0\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    if (N % 2 || N < 2 * S->size) {
        if (!S->rank) fprintf(stderr, "N must be even and >= 2*nprocs\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    S->N = N; S->Re = Re; S->h = 1.0 / N;
    /* explicit stability: diffusion (h^2 Re/4), convection CFL (h/|U|),
       and central-difference advection-diffusion bound 2 nu/|U|^2 (|U| = 1) */
    double dt_diff = S->h * S->h * Re / 4.0, dt_conv = S->h, dt_cd = 2.0 / Re;
    double dtm = dt_diff < dt_conv ? dt_diff : dt_conv;
    if (dt_cd < dtm) dtm = dt_cd;
    S->dt = cfl * dtm;

    /* slab decomposition */
    int base = N / S->size, rem = N % S->size;
    S->j0 = S->rank * base + (S->rank < rem ? S->rank : rem);
    S->nloc = base + (S->rank < rem ? 1 : 0);
    S->j1 = S->j0 + S->nloc;
    S->down = S->rank > 0 ? S->rank - 1 : MPI_PROC_NULL;
    S->up = S->rank < S->size - 1 ? S->rank + 1 : MPI_PROC_NULL;
    S->wu = N + 1; S->wv = N + 2; S->wp = N + 2;
    size_t rows = S->nloc + 2;
    S->u = alloc0(rows * S->wu); S->F = alloc0(rows * S->wu); S->un = alloc0(rows * S->wu);
    S->v = alloc0(rows * S->wv); S->G = alloc0(rows * S->wv); S->vn = alloc0(rows * S->wv);
    double **pp[] = {&S->p, &S->rhs, &S->r, &S->z, &S->d, &S->q, &S->diag};
    for (int k = 0; k < 7; ++k) *pp[k] = alloc0(rows * S->wp);
    for (int jl = 1; jl <= S->nloc; ++jl) {
        int j = S->j0 + jl - 1;
        for (int i = 0; i < N; ++i)
            P(S->diag, i, jl) = (i > 0) + (i < N - 1) + (j > 0) + (j < N - 1);
    }
    apply_bc(S, S->u, S->v);
    if (S->use_dct) dct_setup(S);

    if (!S->rank && !quiet)
        printf("cavity: N=%d Re=%g dt=%.3e nprocs=%d\n", N, Re, S->dt, S->size);
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime(), t = 0.0, res = 1.0;
    long n = 0;
    while (1) {
        res = step(S);
        ++n;
        t += S->dt;
        if (!S->rank && !quiet && n % 2000 == 0)
            printf("  step %7ld  t=%8.3f  |du/dt|max=%.3e  <cg>=%.1f\n", n, t, res,
                   (double)S->cg_iters_total / n);
        if (fixed_steps > 0) { if (n >= fixed_steps) break; }
        else if (res < tol || t >= tmax) break;
    }
    double wall = MPI_Wtime() - t0;
    if (!S->rank && !quiet)
        printf("done: steps=%ld t=%.3f res=%.3e wall=%.2fs\n", n, t, res, wall);
    write_output(S, out, t, n, res, wall);
    MPI_Finalize();
    return 0;
}
