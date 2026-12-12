#!/usr/bin/env python3
"""Strong-scaling analysis of results/scaling/timings.csv.

For every (code, N, P) the best of the repetitions is kept (minimum wall time,
the usual estimator for a noisy shared machine). Produces
figures/strong_scaling.pdf, figures/chorin_breakdown.pdf and
results/tables/scaling.json.
"""
import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cavitylib as L  # noqa: E402

FIG = os.path.join(L.ROOT, "figures")
TAB = os.path.join(L.RES, "tables")
COLOR = {"chorin": "#2a78d6", "icoFoam": "#eb6834"}
NAME = {"chorin": "Solveur maison", "icoFoam": "OpenFOAM"}
MARK = {256: "o", 512: "s"}
LS = {256: "-", 512: "--"}
INK, INK2 = "#0b0b0b", "#52514e"
NCORES = int(os.environ.get("NCORES", os.cpu_count()))  # logical CPUs of the run machine

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight",
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
})


def load():
    rows = list(csv.DictReader(open(os.path.join(L.RES, "scaling", "timings.csv"))))
    best = defaultdict(lambda: None)
    for r in rows:
        key = (r["code"], int(r["N"]), int(r["P"]), int(r["omp"]))
        w = float(r["wall_s"]) / int(r["steps"])
        rec = dict(t_step=w, wall=float(r["wall_s"]), steps=int(r["steps"]),
                   t_poisson=float(r["t_poisson_s"]) / int(r["steps"]) if r["t_poisson_s"] else None,
                   t_comm=float(r["t_comm_s"]) / int(r["steps"]) if r["t_comm_s"] else None)
        if best[key] is None or rec["t_step"] < best[key]["t_step"]:
            best[key] = rec
    return dict(best)


def main():
    best = load()
    out = {"ncores": NCORES, "entries": []}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for code in ("chorin", "icoFoam"):
        for N in (256, 512):
            Ps = sorted(P for (c, n, P, o) in best if c == code and n == N and o == 1)
            if not Ps:
                continue
            t = np.array([best[(code, N, P, 1)]["t_step"] for P in Ps])
            S = t[0] / t
            E = S / np.array(Ps)
            for P, ti, si, ei in zip(Ps, t, S, E):
                e = best[(code, N, P, 1)]
                out["entries"].append(dict(code=code, N=N, P=P, t_step=ti, speedup=si,
                                           efficiency=ei, t_poisson=e["t_poisson"],
                                           t_comm=e["t_comm"],
                                           ns_per_cell_step=ti / N ** 2 * 1e9))
            lab = f"{NAME[code]}, {N}$^2$"
            a1.loglog(Ps, t, LS[N], marker=MARK[N], ms=4, color=COLOR[code], label=lab)
            a2.plot(Ps, S, LS[N], marker=MARK[N], ms=4, color=COLOR[code])
    a1.set_xscale("log", base=2)
    a1.set_xticks([1, 2, 4, 8]); a1.set_xticklabels(["1", "2", "4", "8"])
    a1.set_xlabel("rangs MPI $P$"); a1.set_ylabel("temps par pas (s)")
    a2.plot([1, 8], [1, 8], ":", color=INK2, lw=1, label="idéal")
    if NCORES < 8:  # shade oversubscribed runs only on small machines
        a2.axvspan(NCORES + 0.5, 8.5, color="#f0efec", zorder=0)
        a2.text(NCORES + 0.7, 6.6, f"sur-souscription\n(> {NCORES} cœurs)", fontsize=7, color=INK2)
    a2.set_xlim(0.8, 8.5); a2.set_ylim(0, 8.5)
    a2.set_xticks([1, 2, 4, 8])
    a2.set_xlabel("rangs MPI $P$"); a2.set_ylabel("accélération $S_P = T_1/T_P$")
    if NCORES < 8:
        a1.axvspan(NCORES * 1.41, 9, color="#f0efec", zorder=0)
    a1.set_xlim(0.85, 9)
    fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "strong_scaling.pdf"))
    plt.close(fig)

    # breakdown of the in-house solver step (N = 512)
    N = 512
    Ps = sorted(P for (c, n, P, o) in best if c == "chorin" and n == N and o == 1)
    if Ps:
        tt = np.array([best[("chorin", N, P, 1)]["t_step"] for P in Ps]) * 1e3
        tp = np.array([best[("chorin", N, P, 1)]["t_poisson"] for P in Ps]) * 1e3
        tc = np.array([best[("chorin", N, P, 1)]["t_comm"] for P in Ps]) * 1e3
        other = tt - tp
        fft = tp - tc
        fig, ax = plt.subplots(figsize=(3.8, 3.0))
        x = np.arange(len(Ps))
        ax.bar(x, other, 0.6, color="#2a78d6", label="quantité de mvt + halos")
        ax.bar(x, fft, 0.6, bottom=other, color="#86b6ef", label="DCT (FFTW) + copies",
               edgecolor="#fcfcfb", linewidth=1)
        ax.bar(x, tc, 0.6, bottom=other + fft, color="#eb6834", label="MPI_Alltoall",
               edgecolor="#fcfcfb", linewidth=1)
        ax.set_xticks(x); ax.set_xticklabels([str(P) for P in Ps])
        ax.set_xlabel("rangs MPI $P$"); ax.set_ylabel("ms par pas")
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
        ax.set_title(f"Solveur maison, {N}$^2$", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "chorin_breakdown.pdf"))
        plt.close(fig)

    hyb = {f"P{P}xT{T}": v["t_step"] for (c, n, P, T), v in best.items() if c == "chorin-hybrid"}
    out["hybrid_512"] = hyb
    abl = {}
    for m in ("cg", "dct"):
        d = os.path.join(L.RES, "scaling", f"poisson_{m}")
        if os.path.exists(os.path.join(d, "run.json")):
            abl[m] = L.run_info(d)
    out["poisson_ablation"] = abl
    json.dump(out, open(os.path.join(TAB, "scaling.json"), "w"), indent=1)
    print("scaling analysis done")


if __name__ == "__main__":
    main()
