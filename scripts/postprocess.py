#!/usr/bin/env python3
"""Post-processing of the validation campaign.

Produces, in figures/ and results/tables/:
  * centreline profiles vs Ghia et al. (1982) for Re = 100, 400, 1000;
  * deviation from Ghia at the tabulated points (RMS / max), per code and grid;
  * grid-convergence study: observed order of accuracy from successive
    refinements (profile norms and scalar functionals), Richardson extrapolation;
  * primary-vortex data (psi_min and centre) vs Ghia;
  * streamline / vorticity maps of the finest solutions.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data", "ghia"))
import cavitylib as L          # noqa: E402
import ghia1982 as G           # noqa: E402

FIG = os.path.join(L.ROOT, "figures")
TAB = os.path.join(L.RES, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

RES = (100, 400, 1000)
GRIDS = (32, 64, 128, 256)
CODES = ("chorin", "icoFoam")
LABEL = {"chorin": "Solveur maison (Chorin, MAC)", "icoFoam": "OpenFOAM (icoFoam, PISO)"}
COLOR = {"chorin": "#2a78d6", "icoFoam": "#eb6834"}
STYLE = {"chorin": "-", "icoFoam": "--"}
INK, INK2, GRID_C = "#0b0b0b", "#52514e", "#e4e3df"
# Ghia et al., Table III/V: primary vortex (psi_min, x_c, y_c)
GHIA_VORTEX = {100: (-0.103423, 0.6172, 0.7344),
               400: (-0.113909, 0.5547, 0.6055),
               1000: (-0.117929, 0.5313, 0.5625)}

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.4, "savefig.bbox": "tight",
})


def available(code, Re, N):
    if code == "chorin":
        return os.path.exists(os.path.join(L.ch_dir(Re, N), "u_vertical.dat"))
    c = L.of_case(Re, N)
    return os.path.isdir(c) and len(L.of_times(c)) > 0


# ------------------------------------------------------------------ profiles
def fig_profiles():
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
    for k, Re in enumerate(RES):
        au, av = axes[0, k], axes[1, k]
        for code in CODES:
            for N, lw, alpha in ((256, 1.4, 1.0), (32, 0.9, 0.55)):
                if not available(code, Re, N):
                    continue
                (y, u), (x, v) = L.centrelines(code, Re, N)
                lab = f"{LABEL[code].split(' (')[0]}, {N}$^2$" if k == 0 else None
                au.plot(u, y, STYLE[code], color=COLOR[code], lw=lw, alpha=alpha, label=lab)
                av.plot(x, v, STYLE[code], color=COLOR[code], lw=lw, alpha=alpha)
        au.plot(G.U[Re], G.Y, "o", ms=4, mfc="none", mec=INK, mew=0.9,
                label="Ghia et al. (1982)" if k == 0 else None)
        av.plot(G.X, G.V[Re], "o", ms=4, mfc="none", mec=INK, mew=0.9)
        au.set_title(f"Re = {Re}", color=INK)
        au.set_xlabel("$u(0.5, y)$"); au.set_ylabel("$y$")
        av.set_xlabel("$x$"); av.set_ylabel("$v(x, 0.5)$")
    fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "profiles_vs_ghia.pdf"))
    plt.close(fig)


def ghia_deviation():
    """RMS and max |phi - phi_Ghia| over interior Ghia points (u and v pooled)."""
    rows = []
    for code in CODES:
        for Re in RES:
            for N in GRIDS:
                if not available(code, Re, N):
                    continue
                (y, u), (x, v) = L.centrelines(code, Re, N)
                mu = (G.Y > 0) & (G.Y < 1)
                mv = (G.X > 0) & (G.X < 1)
                du = CubicSpline(y, u)(G.Y[mu]) - G.U[Re][mu]
                dv = CubicSpline(x, v)(G.X[mv]) - G.V[Re][mv]
                d = np.concatenate((du, dv))
                # Ghia Table II, Re = 400, x = 0.9063 is inconsistent with its
                # neighbours (non-monotone); statistics are also given without it
                keep = ~((Re == 400) & np.isclose(G.X[mv], 0.9063))
                dc = np.concatenate((du, dv[keep]))
                rows.append(dict(code=code, Re=Re, N=N,
                                 rms=float(np.sqrt(np.mean(d ** 2))),
                                 max=float(np.max(np.abs(d))),
                                 rms_clean=float(np.sqrt(np.mean(dc ** 2))),
                                 max_clean=float(np.max(np.abs(dc))),
                                 rms_u=float(np.sqrt(np.mean(du ** 2))),
                                 rms_v=float(np.sqrt(np.mean(dv ** 2))),
                                 worst_v_x=float(G.X[mv][np.argmax(np.abs(dv))]),
                                 worst_v=float(np.max(np.abs(dv)))))
    return rows


def ghia_pointwise(Re, N=256):
    """Table of u at Ghia points for both codes (finest grid)."""
    out = []
    data = {c: L.centrelines(c, Re, N) for c in CODES if available(c, Re, N)}
    for yy, ug in zip(G.Y, G.U[Re]):
        r = {"y": float(yy), "ghia": float(ug)}
        for c, ((y, u), _) in data.items():
            r[c] = float(CubicSpline(y, u)(yy))
        out.append(r)
    outv = []
    for xx, vg in zip(G.X, G.V[Re]):
        r = {"x": float(xx), "ghia": float(vg)}
        for c, (_, (x, v)) in data.items():
            r[c] = float(CubicSpline(x, v)(xx))
        outv.append(r)
    return out, outv


# --------------------------------------------------------------- convergence
SAMPLE = np.linspace(0.02, 0.98, 97)


def profile_vec(code, Re, N):
    (y, u), (x, v) = L.centrelines(code, Re, N)
    return np.concatenate((CubicSpline(y, u)(SAMPLE), CubicSpline(x, v)(SAMPLE)))


def functionals(code, Re, N):
    (y, u), (x, v) = L.centrelines(code, Re, N)
    yu, umin = L.extremum(y, u, "min")
    xv1, vmax = L.extremum(x, v, "max")
    xv2, vmin = L.extremum(x, v, "min")
    return {"umin": umin, "vmax": vmax, "vmin": vmin}


def convergence():
    res = {}
    for code in CODES:
        for Re in RES:
            Ns = [N for N in GRIDS if available(code, Re, N)]
            if len(Ns) < 3:
                continue
            vec = {N: profile_vec(code, Re, N) for N in Ns}
            # successive differences d_N = ||phi_N - phi_2N||_rms
            diffs = {N: float(np.sqrt(np.mean((vec[N] - vec[2 * N]) ** 2)))
                     for N in Ns if 2 * N in vec}
            orders = {N: float(np.log2(diffs[N] / diffs[2 * N]))
                      for N in diffs if 2 * N in diffs}
            fun = {N: functionals(code, Re, N) for N in Ns}
            fres = {}
            for key in ("umin", "vmax", "vmin"):
                f = [fun[N][key] for N in Ns]
                ent = {"values": dict(zip(map(str, Ns), f))}
                if len(Ns) >= 3:
                    f1, f2, f3 = f[-3], f[-2], f[-1]  # coarse -> fine
                    r = (f2 - f1) / (f3 - f2) if f3 != f2 else np.nan
                    p = float(np.log2(abs(r))) if np.isfinite(r) and r != 0 else np.nan
                    ent["p_obs"] = p
                    ent["oscillatory"] = bool(r < 0)
                    pe = p if (np.isfinite(p) and p > 0.5) else 2.0
                    ent["richardson"] = float(f3 + (f3 - f2) / (2 ** pe - 1))
                    # Roache GCI, safety factor 1.25 on the finest grid
                    ent["gci_fine"] = float(1.25 * abs((f3 - f2) / f3) / (2 ** pe - 1))
                fres[key] = ent
            res[(code, Re)] = dict(diffs=diffs, orders=orders, functionals=fres)
    return res


def fig_convergence(conv):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for k, Re in enumerate(RES):
        ax = axes[k]
        for code in CODES:
            c = conv.get((code, Re))
            if not c:
                continue
            Ns = sorted(c["diffs"])
            h = [1.0 / N for N in Ns]
            d = [c["diffs"][N] for N in Ns]
            ax.loglog(h, d, STYLE[code], marker="o", ms=4, color=COLOR[code],
                      label=LABEL[code].split(" (")[0] if k == 0 else None)
        # slope-2 reference triangle
        h0 = np.array([1 / 128, 1 / 64])
        ref = 3e-3 * (h0 / h0[0]) ** 2
        ax.loglog(h0, ref * (0.2 if Re == 100 else 0.6), ":", color=INK2, lw=1)
        ax.text(h0[1] * 1.05, ref[1] * (0.2 if Re == 100 else 0.6), "pente 2",
                color=INK2, fontsize=7, va="center")
        ax.set_title(f"Re = {Re}", color=INK)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("$h$ (maillage grossier du couple)")
        if k == 0:
            ax.set_ylabel(r"$\|\phi_{h}-\phi_{h/2}\|_{\mathrm{rms}}$")
    fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "grid_convergence.pdf"))
    plt.close(fig)


def fig_ghia_error(dev):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for k, Re in enumerate(RES):
        ax = axes[k]
        for code in CODES:
            r = sorted([d for d in dev if d["code"] == code and d["Re"] == Re],
                       key=lambda d: d["N"])
            if not r:
                continue
            ax.loglog([1 / d["N"] for d in r], [d["rms_clean"] for d in r], STYLE[code],
                      marker="o", ms=4, color=COLOR[code],
                      label=LABEL[code].split(" (")[0] if k == 0 else None)
        ax.set_title(f"Re = {Re}", color=INK)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("$h$")
        if k == 0:
            ax.set_ylabel("écart RMS à Ghia et al.")
    fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "error_vs_ghia.pdf"))
    plt.close(fig)


# ------------------------------------------------------------ vortex & maps
def field(code, Re, N):
    if code == "chorin":
        return L.ch_field(Re, N)
    return L.of_field(L.of_case(Re, N), N)


def streamfunction(u, N):
    """psi(x_i, y) = int_0^y u dy at cell-centre columns (trapezoid, psi(0)=0)."""
    h = 1.0 / N
    psi = np.zeros((N + 1, N))   # rows: y = 0, h/2+..., use node heights 0,h,...
    # integrate u from wall (u=0 at y=0) through cell centres
    yc = (np.arange(N) + 0.5) * h
    yy = np.concatenate(([0.0], yc, [1.0]))
    uu = np.vstack((np.zeros((1, N)), u, np.ones((1, N))))
    from scipy.integrate import cumulative_trapezoid
    psi = cumulative_trapezoid(uu, yy, axis=0, initial=0.0)
    return yy, psi


def vortex(code, Re, N):
    u, v = field(code, Re, N)
    yy, psi = streamfunction(u, N)
    xc = (np.arange(N) + 0.5) / N
    sp = RectBivariateSpline(yy, xc, psi, kx=3, ky=3)
    j, i = np.unravel_index(np.argmin(psi), psi.shape)
    from scipy.optimize import minimize
    r = minimize(lambda z: sp(z[0], z[1])[0, 0], x0=[yy[j], xc[i]],
                 method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10})
    return float(r.fun), float(r.x[1]), float(r.x[0])


def fig_maps():
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9))
    for k, Re in enumerate(RES):
        for row, code in enumerate(CODES):
            ax = axes[row, k]
            N = 256
            if not available(code, Re, N):
                ax.set_axis_off()
                continue
            u, v = field(code, Re, N)
            xc = (np.arange(N) + 0.5) / N
            h = 1.0 / N
            om = np.gradient(v, h, axis=1) - np.gradient(u, h, axis=0)
            lev = np.linspace(-5, 5, 21)
            ax.contourf(xc, xc, np.clip(om, -5, 5), levels=lev, cmap="RdBu_r")
            ax.streamplot(xc, xc, u, v, density=1.4, color=INK, linewidth=0.45,
                          arrowsize=0.5)
            ax.set_aspect("equal")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
            ax.grid(False)
            ax.set_title(f"{'Maison' if code == 'chorin' else 'OpenFOAM'}, Re = {Re}",
                         color=INK, fontsize=8)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-5, 5))
    cb = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label(r"vorticité $\omega_z$ (écrêtée à $\pm 5$)")
    fig.savefig(os.path.join(FIG, "streamlines_vorticity.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- code diff
def code_difference():
    out = []
    for Re in RES:
        for N in GRIDS:
            if available("chorin", Re, N) and available("icoFoam", Re, N):
                a = profile_vec("chorin", Re, N)
                b = profile_vec("icoFoam", Re, N)
                out.append(dict(Re=Re, N=N, rms=float(np.sqrt(np.mean((a - b) ** 2))),
                                max=float(np.max(np.abs(a - b)))))
    return out


def steady_check():
    """Change of the OpenFOAM centrelines over the last written interval."""
    out = []
    for Re in RES:
        for N in GRIDS:
            if not available("icoFoam", Re, N):
                continue
            c = L.of_case(Re, N)
            info = L.run_info(c)
            out.append(dict(Re=Re, N=N, steps=info["steps"], wall_s=info["wall_s"],
                            t_final=info["t_final"]))
    for Re in RES:
        for N in GRIDS:
            if available("chorin", Re, N):
                info = L.run_info(L.ch_dir(Re, N))
                out.append(dict(Re=Re, N=N, steps=info["steps"], wall_s=info["wall_s"],
                                t_final=info["t_final"], residual=info["residual"],
                                code="chorin"))
    return out


def main():
    fig_profiles()
    dev = ghia_deviation()
    conv = convergence()
    fig_convergence(conv)
    fig_ghia_error(dev)
    fig_maps()
    vort = []
    for Re in RES:
        for code in CODES:
            for N in GRIDS:
                if available(code, Re, N):
                    psi, xc, yc = vortex(code, Re, N)
                    vort.append(dict(code=code, Re=Re, N=N, psi_min=psi, xc=xc, yc=yc))
    vrich = {}
    for code in CODES:
        for Re in RES:
            v = {d["N"]: d["psi_min"] for d in vort if d["code"] == code and d["Re"] == Re}
            if all(N in v for N in (64, 128, 256)):
                f1, f2, f3 = v[64], v[128], v[256]
                p = float(np.log2(abs((f2 - f1) / (f3 - f2))))
                vrich[f"{code}|{Re}"] = dict(p_obs=p, richardson=float(f3 + (f3 - f2) / (2 ** p - 1)))
    summary = dict(
        vortex_richardson=vrich,
        ghia_deviation=dev,
        convergence={f"{c}|{r}": v for (c, r), v in conv.items()},
        vortex=vort, ghia_vortex=GHIA_VORTEX,
        code_difference=code_difference(),
        runs=steady_check(),
        pointwise={Re: ghia_pointwise(Re) for Re in RES
                   if available("chorin", Re, 256) or available("icoFoam", Re, 256)},
    )
    with open(os.path.join(TAB, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    print("post-processing done")


if __name__ == "__main__":
    main()
