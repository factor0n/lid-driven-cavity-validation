#!/usr/bin/env python3
"""Generate the LaTeX tables and number macros used by the report from
results/tables/summary.json and results/tables/scaling.json.
Output: report/generated/*.tex
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import cavitylib as L  # noqa: E402

OUT = os.path.join(L.ROOT, "report", "generated")
os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(L.RES, "tables", "summary.json")))
SC_PATH = os.path.join(L.RES, "tables", "scaling.json")
SC = json.load(open(SC_PATH)) if os.path.exists(SC_PATH) else None
RES = (100, 400, 1000)
GRIDS = (32, 64, 128, 256)
CN = {"chorin": "Maison", "icoFoam": "OpenFOAM"}


def num(x, d=4):
    return f"{x:.{d}f}".replace("-", "$-$")


def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return f"\\num{{{m}e{int(e)}}}"


def w(name, s):
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(s)


# ------------------------------------------------------------- Ghia deviation
dev = {(d["code"], d["Re"], d["N"]): d for d in S["ghia_deviation"]}
lines = [r"\begin{tabular}{ll" + "r" * 8 + "}", r"\toprule",
         r" & & \multicolumn{4}{c}{écart RMS ($\times 10^{-3}$)} & \multicolumn{4}{c}{écart max ($\times 10^{-3}$)}\\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
         r"Re & Code & $32^2$ & $64^2$ & $128^2$ & $256^2$ & $32^2$ & $64^2$ & $128^2$ & $256^2$\\", r"\midrule"]
for Re in RES:
    for k, code in enumerate(("chorin", "icoFoam")):
        cells = []
        for key in ("rms_clean", "max_clean"):
            for N in GRIDS:
                d = dev.get((code, Re, N))
                cells.append(f"{1e3 * d[key]:.2f}" if d else "--")
        lines.append((rf"\multirow{{2}}{{*}}{{{Re}}}" if k == 0 else "") +
                     f" & {CN[code]} & " + " & ".join(cells) + r"\\")
    if Re != RES[-1]:
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
w("tab_ghia_dev.tex", "\n".join(lines) + "\n")

# ----------------------------------------------------- code-to-code difference
cd = {(d["Re"], d["N"]): d for d in S["code_difference"]}
lines = [r"\begin{tabular}{l" + "r" * 4 + "r}", r"\toprule",
         r"Re & $32^2$ & $64^2$ & $128^2$ & $256^2$ & ordre (64$\to$256)\\", r"\midrule"]
import math  # noqa: E402
for Re in RES:
    vals = [cd.get((Re, N)) for N in GRIDS]
    cells = [sci(v["rms"], 2) if v else "--" for v in vals]
    p = "--"
    if vals[1] and vals[3]:
        p = f"{math.log2(vals[1]['rms'] / vals[3]['rms']) / 2:.2f}"
    lines.append(f"{Re} & " + " & ".join(cells) + f" & {p}\\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
w("tab_code_diff.tex", "\n".join(lines) + "\n")

# ------------------------------------------------------------- orders / GCI
conv = S["convergence"]
lines = [r"\begin{tabular}{llcccrrrr}", r"\toprule",
         r"Re & Code & $p_{32}$ & $p_{64}$ & $p_{\min u}$ & $u_{\min}$ ($256^2$) & $u_{\min}$ (Richardson) & GCI$_{256}$ (\%) & $p_{v_{\min}}$\\",
         r"\midrule"]
for Re in RES:
    for k, code in enumerate(("chorin", "icoFoam")):
        c = conv.get(f"{code}|{Re}")
        if not c:
            continue
        o = c["orders"]
        f = c["functionals"]
        pu = f["umin"].get("p_obs", float("nan"))
        lines.append((rf"\multirow{{2}}{{*}}{{{Re}}}" if k == 0 else "") +
                     f" & {CN[code]} & {o.get('32', float('nan')):.2f} & "
                     f"{o.get('64', float('nan')):.2f} & {pu:.2f} & "
                     f"{num(f['umin']['values'][str(max(int(n) for n in f['umin']['values']))], 5)} & "
                     f"{num(f['umin']['richardson'], 5)} & {100 * f['umin']['gci_fine']:.3f} & "
                     f"{f['vmin'].get('p_obs', float('nan')):.2f}\\\\")
    if Re != RES[-1]:
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
w("tab_orders.tex", "\n".join(lines) + "\n")

# --------------------------------------------------------------- vortex table
GV = {int(k): v for k, v in S["ghia_vortex"].items()}
vr = S.get("vortex_richardson", {})
vt = {(d["code"], d["Re"], d["N"]): d for d in S["vortex"]}
lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Re & Source & $\psi_{\min}$ & $x_c$ & $y_c$ & $\psi_{\min}$ extrapolé\\", r"\midrule"]
for Re in RES:
    g = GV[Re]
    lines.append(rf"\multirow{{3}}{{*}}{{{Re}}} & Ghia et al. ($129^2$) & {num(g[0], 6)} & {g[1]:.4f} & {g[2]:.4f} & --\\")
    for code in ("chorin", "icoFoam"):
        d = vt.get((code, Re, 256))
        if not d:
            continue
        r = vr.get(f"{code}|{Re}")
        lines.append(f" & {CN[code]} ($256^2$) & {num(d['psi_min'], 6)} & {d['xc']:.4f} & {d['yc']:.4f} & "
                     + (num(r["richardson"], 6) if r else "--") + r"\\")
    if Re != RES[-1]:
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
w("tab_vortex.tex", "\n".join(lines) + "\n")

# --------------------------------------------------- pointwise (appendix)
for Re in RES:
    pw = S["pointwise"].get(str(Re))
    if not pw:
        continue
    pu, pv = pw
    lines = [r"\begin{tabular}{rrrr@{\hspace{2.5em}}rrrr}", r"\toprule",
             r"$y$ & Ghia & Maison & OpenFOAM & $x$ & Ghia & Maison & OpenFOAM\\", r"\midrule"]
    for a, b in zip(pu, pv):
        flag = r"$^{\dagger}$" if (Re == 400 and abs(b["x"] - 0.9063) < 1e-6) else ""
        lines.append(f"{a['y']:.4f} & {num(a['ghia'], 5)} & {num(a.get('chorin', float('nan')), 5)} & "
                     f"{num(a.get('icoFoam', float('nan')), 5)} & {b['x']:.4f} & {num(b['ghia'], 5)}{flag} & "
                     f"{num(b.get('chorin', float('nan')), 5)} & {num(b.get('icoFoam', float('nan')), 5)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w(f"tab_pointwise_{Re}.tex", "\n".join(lines) + "\n")

# ---------------------------------------------------------------- run costs
runs = S["runs"]
lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Code & Re & $N$ & $t_{\mathrm{fin}}$ & pas de temps & temps mur (s)\\", r"\midrule"]
for code in ("chorin", "icoFoam"):
    for Re in RES:
        for N in GRIDS:
            r = [x for x in runs if x["Re"] == Re and x["N"] == N and
                 (x.get("code") == "chorin") == (code == "chorin")]
            if r:
                r = r[0]
                lines.append(f"{CN[code]} & {Re} & {N} & {r['t_final']:.1f} & {r['steps']} & {r['wall_s']:.2f}\\\\")
    if code == "chorin":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
w("tab_runs.tex", "\n".join(lines) + "\n")

# ------------------------------------------------------------------ scaling
if SC:
    E = {(e["code"], e["N"], e["P"]): e for e in SC["entries"]}
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Code & $N$ & $P$ & temps/pas (ms) & ns/(maille$\cdot$pas) & $S_P$ & $E_P$ (\%)\\", r"\midrule"]
    for code in ("chorin", "icoFoam"):
        for N in (256, 512):
            for P in (1, 2, 4, 8):
                e = E.get((code, N, P))
                if e:
                    lines.append(f"{CN[code]} & {N} & {P} & {1e3 * e['t_step']:.2f} & "
                                 f"{e['ns_per_cell_step']:.1f} & {e['speedup']:.2f} & {100 * e['efficiency']:.0f}\\\\")
        if code == "chorin":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_scaling.tex", "\n".join(lines) + "\n")

# ---------------------------------------------------------------- macros
mac = []


def m(name, val):
    mac.append(f"\\newcommand{{\\{name}}}{{{val}}}")


for Re, tag in zip(RES, ("A", "B", "C")):
    for code, ct in (("chorin", "Ch"), ("icoFoam", "Of")):
        d = dev.get((code, Re, 256))
        if d:
            m(f"dev{ct}{tag}", f"{1e3 * d['rms_clean']:.1f}")
            m(f"devraw{ct}{tag}", f"{1e3 * d['rms']:.1f}")
        c = conv.get(f"{code}|{Re}")
        if c:
            m(f"pu{ct}{tag}", f"{c['functionals']['umin'].get('p_obs', float('nan')):.2f}")
            m(f"pp{ct}{tag}", f"{c['orders'].get('64', float('nan')):.2f}")
    d = cd.get((Re, 256))
    if d:
        m(f"cdiff{tag}", sci(d["rms"], 1))
if SC:
    ab = SC.get("poisson_ablation", {})
    if "cg" in ab and "dct" in ab:
        m("ablCG", f"{ab['cg']['wall_s']:.1f}")
        m("ablDCT", f"{ab['dct']['wall_s']:.2f}")
        m("ablIt", f"{ab['cg']['cg_iters_total'] / ab['cg']['steps']:.0f}")
        m("ablRatio", f"{ab['cg']['wall_s'] / ab['dct']['wall_s']:.0f}")
    h = SC.get("hybrid_512", {})
    if h:
        m("hybMPI", f"{1e3 * h.get('P2xT1', float('nan')):.1f}")
        m("hybOMP", f"{1e3 * h.get('P1xT2', float('nan')):.1f}")
    m("ncores", str(SC["ncores"]))
w("macros.tex", "\n".join(mac) + "\n")
print("tables written to", OUT)

# ------------------------------------------- Re = 1000 vs Botella & Peyret
# Botella & Peyret (1998), spectral Chebyshev solution (N = 160), Tables 7-9,
# coordinates mapped to the present frame (lid at y = 1 moving towards +x).
BP = {"umin": -0.3885698, "vmax": 0.3769447, "vmin": -0.5270771, "psi": -0.1189366}
vt1000 = {d["code"]: d for d in S["vortex"] if d["Re"] == 1000 and d["N"] == 256}
lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Source & $u_{\min}$ & $v_{\max}$ & $v_{\min}$ & $\psi_{\min}$\\", r"\midrule",
         rf"Botella \& Peyret (spectral) & {num(BP['umin'], 5)} & {num(BP['vmax'], 5)} & {num(BP['vmin'], 5)} & {num(BP['psi'], 5)}\\",
         r"\midrule"]
for code in ("chorin", "icoFoam"):
    c = conv.get(f"{code}|1000")
    if not c:
        continue
    f = c["functionals"]
    big = str(max(int(n) for n in f["umin"]["values"]))
    psi = vt1000.get(code, {}).get("psi_min", float("nan"))
    psix = vr.get(f"{code}|1000", {}).get("richardson", float("nan"))
    lines.append(f"{CN[code]}, $256^2$ & {num(f['umin']['values'][big], 5)} & {num(f['vmax']['values'][big], 5)} & "
                 f"{num(f['vmin']['values'][big], 5)} & {num(psi, 5)}\\\\")
    lines.append(f"{CN[code]}, Richardson & {num(f['umin']['richardson'], 5)} & {num(f['vmax']['richardson'], 5)} & "
                 f"{num(f['vmin']['richardson'], 5)} & {num(psix, 5)}\\\\")
    errs = [abs(f[k]["richardson"] - BP[k]) for k in ("umin", "vmax", "vmin")]
    m(f"bp{'Ch' if code == 'chorin' else 'Of'}", sci(max(errs), 1))
lines += [r"\bottomrule", r"\end{tabular}"]
w("tab_botella.tex", "\n".join(lines) + "\n")
w("macros.tex", "\n".join(mac) + "\n")

# ------------------------------------------ time to solution (256^2, P = 2)
lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{Solveur maison} & \multicolumn{3}{c}{OpenFOAM}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Re & pas & ms/pas & total (s) & pas & ms/pas & total (s)\\", r"\midrule"]
ratios = []
for Re in RES:
    rc = [x for x in runs if x["Re"] == Re and x["N"] == 256 and x.get("code") == "chorin"][0]
    ro = [x for x in runs if x["Re"] == Re and x["N"] == 256 and x.get("code") != "chorin"][0]
    ratios.append(ro["wall_s"] / rc["wall_s"])
    lines.append(f"{Re} & {rc['steps']} & {1e3 * rc['wall_s'] / rc['steps']:.2f} & {rc['wall_s']:.1f} & "
                 f"{ro['steps']} & {1e3 * ro['wall_s'] / ro['steps']:.1f} & {ro['wall_s']:.0f}\\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
w("tab_tts.tex", "\n".join(lines) + "\n")
m("ttsMin", f"{min(ratios):.0f}")
m("ttsMax", f"{max(ratios):.0f}")
w("macros.tex", "\n".join(mac) + "\n")
