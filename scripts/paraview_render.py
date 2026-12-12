"""ParaView (pvbatch) rendering of the finest solutions.

    xvfb-run -a pvbatch scripts/paraview_render.py [Re ...]

For each Re, renders |U| with stream tracers for
  * the in-house solver (legacy VTK written by the solver),
  * OpenFOAM (native reader through an empty <case>.foam file),
and writes figures/paraview_<code>_Re<Re>.png.
"""
import os
import sys

from paraview.simple import (ColorBy, CreateView, GetColorTransferFunction,
                             LegacyVTKReader, OpenFOAMReader, Render,
                             SaveScreenshot, Show, StreamTracer, Hide,
                             CellDatatoPointData, Slice, GetScalarBar)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "figures")
N = 256
res_list = [int(a) for a in sys.argv[1:]] or [100, 400, 1000]


def style(view, src, array, title):
    disp = Show(src, view)
    ColorBy(disp, ("POINTS", array, "Magnitude"))
    lut = GetColorTransferFunction(array)
    lut.ApplyPreset("Viridis (matplotlib)", True)
    lut.RescaleTransferFunction(0.0, 1.0)
    disp.SetScalarBarVisibility(view, True)
    bar = GetScalarBar(lut, view)
    bar.Title, bar.ComponentTitle = "|U|", ""
    bar.TitleColor = bar.LabelColor = [0.05, 0.05, 0.05]
    bar.TitleFontSize, bar.LabelFontSize = 20, 16
    bar.ScalarBarLength = 0.6
    bar.WindowLocation = "Any Location"
    bar.Orientation = "Vertical"
    bar.Position = [0.885, 0.2]
    bar.RangeLabelFormat = "%.1f"
    return disp


def streamlines(view, src, array, z=0.0):
    st = StreamTracer(Input=src, SeedType="Line")
    st.SeedType.Point1 = [0.5, 0.02, z]
    st.SeedType.Point2 = [0.5, 0.98, z]
    st.SeedType.Resolution = 40
    st.Vectors = ["POINTS", array]
    st.MaximumStreamlineLength = 20.0
    d = Show(st, view)
    d.ColorArrayName = ['POINTS', '']
    d.AmbientColor = d.DiffuseColor = [1.0, 1.0, 1.0]
    d.LineWidth = 1.0
    return st


def camera(view):
    view.ViewSize = [1000, 820]
    view.OrientationAxesVisibility = 0
    view.CameraPosition = [0.6, 0.5, 3.0]
    view.CameraFocalPoint = [0.6, 0.5, 0.0]
    view.CameraViewUp = [0.0, 1.0, 0.0]
    view.CameraParallelProjection = 1
    view.CameraParallelScale = 0.56
    view.Background = [1, 1, 1]
    try:
        view.UseColorPaletteForBackground = 0
    except AttributeError:
        pass


for Re in res_list:
    # in-house solver
    vtk = os.path.join(ROOT, "results", "chorin", f"Re{Re}_N{N}", "fields.vtk")
    if os.path.exists(vtk):
        view = CreateView("RenderView")
        camera(view)
        src = LegacyVTKReader(FileNames=[vtk])
        style(view, src, "U", "chorin")
        streamlines(view, src, "U")
        Render(view)
        SaveScreenshot(os.path.join(FIG, f"paraview_chorin_Re{Re}.png"), view,
                       ImageResolution=[1000, 820])
    # OpenFOAM
    import glob
    cands = sorted(d for d in glob.glob(os.path.join(ROOT, "openfoam", "runs", f"Re{Re}_N{N}_np*"))
                   if not d.endswith("_bench"))
    case = cands[-1] if cands else ""
    if os.path.isdir(case):
        foam = os.path.join(case, "case.foam")
        open(foam, "a").close()
        view = CreateView("RenderView")
        camera(view)
        rd = OpenFOAMReader(FileName=foam)
        rd.MeshRegions = ["internalMesh"]
        rd.CellArrays = ["U", "p"]
        rd.UpdatePipeline(max(rd.TimestepValues) if rd.TimestepValues else 0)
        view.ViewTime = max(rd.TimestepValues) if rd.TimestepValues else 0
        sl = Slice(Input=rd)
        sl.SliceType.Origin = [0.5, 0.5, 0.05]
        sl.SliceType.Normal = [0, 0, 1]
        pt = CellDatatoPointData(Input=sl)
        style(view, pt, "U", "icoFoam")
        streamlines(view, pt, "U", z=0.05)
        Render(view)
        SaveScreenshot(os.path.join(FIG, f"paraview_icoFoam_Re{Re}.png"), view,
                       ImageResolution=[1000, 820])
print("paraview rendering done")
