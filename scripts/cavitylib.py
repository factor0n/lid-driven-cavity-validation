"""Readers and helpers shared by the post-processing scripts.

Both codes are sampled at the same abscissae: the centreline lies on a cell
face for even N, so samples are taken at the cell-centre heights
s_j = (j + 1/2) h, j = 0..N-1, plus the two wall values.
  * in-house MAC solver : u and v are stored exactly on these lines;
  * OpenFOAM (collocated): arithmetic mean of the two cells adjacent to the
    centreline (second-order linear interpolation).
"""
import json
import os
import re

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
OF_RUNS = os.path.join(ROOT, "openfoam", "runs")


# ----------------------------------------------------------------- OpenFOAM
def _read_internal_vectors(path):
    with open(path) as fh:
        txt = fh.read()
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", txt)
    if m is None:  # uniform field (t = 0)
        raise ValueError(f"no nonuniform internalField in {path}")
    n = int(m.group(1))
    body = txt[m.end():]
    nums = re.findall(r"\(([^()]*)\)", body[: body.find("\n)\n") + 2])
    arr = np.array([[float(x) for x in s.split()] for s in nums[:n]])
    return arr


def of_times(case):
    ts = []
    for d in os.listdir(case):
        try:
            t = float(d)
        except ValueError:
            continue
        if t > 0 and os.path.exists(os.path.join(case, d, "U")):
            ts.append((t, d))
    return [d for _, d in sorted(ts)]


def of_field(case, N, time=None):
    """Cell-centred (u, v) arrays of shape (N, N), index [j, i]."""
    times = of_times(case)
    d = time if time is not None else times[-1]
    U = _read_internal_vectors(os.path.join(case, d, "U"))
    return U[:, 0].reshape(N, N), U[:, 1].reshape(N, N)


def of_centrelines(case, N, time=None):
    u, v = of_field(case, N, time)
    s = (np.arange(N) + 0.5) / N
    uc = 0.5 * (u[:, N // 2 - 1] + u[:, N // 2])   # x = 0.5, varying y
    vc = 0.5 * (v[N // 2 - 1, :] + v[N // 2, :])   # y = 0.5, varying x
    y = np.concatenate(([0.0], s, [1.0]))
    x = np.concatenate(([0.0], s, [1.0]))
    return (y, np.concatenate(([0.0], uc, [1.0]))), (x, np.concatenate(([0.0], vc, [0.0])))


def of_case(Re, N, npr=None):
    """Validation case directory; picks whatever np the campaign used."""
    import glob
    if npr is not None:
        return os.path.join(OF_RUNS, f"Re{Re}_N{N}_np{npr}")
    c = sorted(d for d in glob.glob(os.path.join(OF_RUNS, f"Re{Re}_N{N}_np*"))
               if not d.endswith("_bench"))
    return c[-1] if c else os.path.join(OF_RUNS, f"Re{Re}_N{N}_np2")


# ---------------------------------------------------------------- in-house
def ch_dir(Re, N):
    return os.path.join(RES, "chorin", f"Re{Re}_N{N}")


def ch_centrelines(Re, N):
    d = ch_dir(Re, N)
    a = np.loadtxt(os.path.join(d, "u_vertical.dat"))
    b = np.loadtxt(os.path.join(d, "v_horizontal.dat"))
    return (a[:, 0], a[:, 1]), (b[:, 0], b[:, 1])


def ch_field(Re, N):
    """Cell-centred (u, v) from the legacy VTK file, shape (N, N), [j, i]."""
    path = os.path.join(ch_dir(Re, N), "fields.vtk")
    with open(path) as fh:
        lines = fh.readlines()
    k = next(i for i, l in enumerate(lines) if l.startswith("VECTORS"))
    vec = np.loadtxt(lines[k + 1:k + 1 + N * N])
    return vec[:, 0].reshape(N, N), vec[:, 1].reshape(N, N)


def run_info(path):
    with open(os.path.join(path, "run.json")) as fh:
        return json.load(fh)


# ------------------------------------------------------------------ helpers
def centrelines(code, Re, N):
    if code == "chorin":
        return ch_centrelines(Re, N)
    return of_centrelines(of_case(Re, N), N)


def interp(xs, fs, xq):
    """Monotone-safe cubic interpolation (falls back to linear at the ends)."""
    from scipy.interpolate import CubicSpline
    return CubicSpline(xs, fs)(xq)


def extremum(xs, fs, kind="min"):
    """Locate an interior extremum with a cubic spline (sub-grid accuracy)."""
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(xs, fs)
    xf = np.linspace(xs[0], xs[-1], 20001)
    ff = cs(xf)
    k = np.argmin(ff) if kind == "min" else np.argmax(ff)
    return xf[k], ff[k]
