"""Convert the PNG figures produced by the analyses into PLOS-ready TIFF files.

Main figures -> plos_figures/Fig1.tif ... Fig12.tif
Supporting figures -> plos_figures/S1_Fig.tif ... S19_Fig.tif

PLOS Computational Biology requirements: TIFF with LZW compression, RGB, 300-600 dpi, width at most 7.5 in (2250 px at
300 dpi) and height at most 8.75 in (2625 px at 300 dpi).
"""
import os, sys
from PIL import Image

SRC = os.environ.get("LVTB_FIGDIR", "figures_png")
DST = sys.argv[1] if len(sys.argv) > 1 else "plos_figures"
DPI = 300
MAXW, MAXH = int(7.5*DPI), int(8.75*DPI)

MAIN = ["full_vs_core", "schematic", "lesion_bacilli_diameter", "phase_planes_d60", "iteration_phase_planes_controlled",
        "iteration_phase_planes_escaped", "escapes_macrophages", "escape_analysis", "kscan_state_d60",
        "lesion_schematics_scaled", "sensitivity_prcc", "calibration_trajectories"]
SUPP = ["series_H1", "series_H2", "series_H3", "lesion_necrosis", "series_d60", "escaped_vs_controlled_H3", "escape_day",
        "escapes_neutrophils", "escapes_foamy", "kscan_escapes_collapses", "lesion_schematics", "lesion_key", "oat_escape",
        "oat_bacilli", "th1_th17_grid", "calibration_ranges", "calibration_ranges_Luciw", "calibration_trajectories_Luciw",
        "population"]


def convert(name, out):
    im = Image.open(os.path.join(SRC, name + ".png"))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[-1]); im = bg
    else:
        im = im.convert("RGB")
    s = min(1.0, MAXW/im.width, MAXH/im.height)
    if s < 1:
        im = im.resize((int(im.width*s), int(im.height*s)), Image.LANCZOS)
    im.save(out, compression="tiff_lzw", dpi=(DPI, DPI))
    return im.size


if __name__ == "__main__":
    os.makedirs(DST, exist_ok=True)
    for i, n in enumerate(MAIN, 1):
        print("Fig%d" % i, n, convert(n, os.path.join(DST, "Fig%d.tif" % i)))
    for i, n in enumerate(SUPP, 1):
        print("S%d_Fig" % i, n, convert(n, os.path.join(DST, "S%d_Fig.tif" % i)))
